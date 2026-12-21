/* Shared native worker extension. All paths come from fixed names or 32-byte
 * digests, never from the wire. A hit must pass the same SHA-256 check as a
 * new upload. CUDA receives the bytes we checked, not a reopened pathname. */
enum { MAX_ITEMS = 256, MAX_BATCH = 64 << 20, MAX_SPANS = 65536 };
#define STORE_LIMIT (UINT64_C(2) << 30)
#define MAX_AGE (7 * 86400)

typedef struct {
    uint32_t op, id, size, base_size;
    uint64_t offset;
    unsigned char hash[32], base[32];
} Item;
typedef struct { uint32_t dst, src, length; } Span;
_Static_assert(sizeof(Item) == 88 && sizeof(Span) == 12, "Invalid cache ABI");

static int cache_ready;
/* A persistent Studio snapshot has its own directory and session lock. The
 * optional LRU cache can be used independently by the same worker process. */
static int in_daily, daily_mode;
static char daily_name[48];
static unsigned char *(*hash256)(const unsigned char *, size_t, unsigned char *);

static int valid_digest(const void *data, size_t size, const unsigned char *expected) {
    unsigned char got[32];
    return hash256(data, size, got) && !memcmp(got, expected, 32);
}

static void key_name(const unsigned char hash[32], char out[65]) {
    const char digits[] = "0123456789abcdef";
    for (size_t i = 0; i < 32; i++) {
        out[2*i] = digits[hash[i] >> 4];
        out[2*i+1] = digits[hash[i] & 15];
    }
    out[64] = 0;
}

/* Both platforms share the same filename, age and eviction rules. */
typedef struct { char key[65]; int64_t used; uint64_t bytes; } Stored;
typedef struct { Stored *items; size_t n, cap; uint64_t total; } Listing;
static int scan_store(Listing *list);
static int remove_cached(const char *key);

static int cache_name(const char *key) {
    size_t size = strlen(key);
    if (size == 38 && !strncmp(key, ".part-", 6)) key += 6;
    else if (size != 64) return 0;
    return !key[strspn(key, "0123456789abcdef")];
}

static int record_file(Listing *list, const char *key, int64_t used, uint64_t size, int expired) {
    if ((key[0] == '.' || (expired && !in_daily)) && remove_cached(key)) return 1;
    if (list->n == list->cap) {
        list->cap = list->cap ? list->cap * 2 : 64;
        Stored *more = realloc(list->items, list->cap * sizeof(*more));
        if (!more) return 0;
        list->items = more;
    }
    Stored *file = &list->items[list->n++];
    strcpy(file->key, key);
    file->used = used;
    file->bytes = size;
    list->total += size;
    return 1;
}

static int oldest_first(const void *a, const void *b) {
    int64_t x = ((const Stored *)a)->used, y = ((const Stored *)b)->used;
    return (x > y) - (x < y);
}

/* Called under the writer lock. Eviction cannot affect active buffers. */
static int make_space(uint64_t wanted) {
    Listing list = {0};
    list.total = wanted;
    int ok = scan_store(&list);
    size_t left = list.n;
    if (ok && (list.total > STORE_LIMIT || left >= 4096)) {
        if (left > 1) qsort(list.items, left, sizeof(Stored), oldest_first);
        for (size_t i = 0; i < list.n && (list.total > STORE_LIMIT || left >= 4096); ++i) {
            if (remove_cached(list.items[i].key)) {
                list.total -= list.items[i].bytes;
                left--;
            }
        }
    }
    free(list.items);
    return ok && left < 4096 && list.total <= STORE_LIMIT;
}

#ifdef _WIN32
#include "_cuda_cache_windows.h"
#else
#include <dirent.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static int store_fds[2] = {-1, -1};
#define store store_fds[in_daily]

/* Cache writes never require a fallback to a shared writable directory. */
static int private_store(void) {
    const char *home = getenv("HOME");
    if (!home || home[0] != '/') return -1;
    int flags = O_DIRECTORY | O_NOFOLLOW | O_RDONLY | O_CLOEXEC;
    int dir = open(home, flags);
    const char *parts[] = {".cache", "sandevistan", in_daily ? daily_name : "blocks-v1"};
    for (size_t i = 0; dir >= 0 && i < 3; ++i) {
        int child = -1;
        if (!mkdirat(dir, parts[i], 0700) || errno == EEXIST)
            child = openat(dir, parts[i], flags);
        close(dir);
        struct stat st;
        if (child < 0) return -1;
        if (fstat(child, &st) || st.st_uid != geteuid() || (st.st_mode & (i == 2 ? 077 : 022))) {
            close(child);
            return -1;
        }
        dir = child;
    }
    return dir;
}

static int remove_cached(const char *key) {
    return !unlinkat(store, key, 0);
}

static int scan_store(Listing *list) {
    int fd = openat(store, ".", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (fd < 0) return 0;
    DIR *dir = fdopendir(fd);
    if (!dir) { close(fd); return 0; }
    time_t now = time(NULL);
    int ok = 1;
    for (;;) {
        errno = 0;
        struct dirent *entry = readdir(dir);
        if (!entry) { if (errno) ok = 0; break; }
        const char *key = entry->d_name;
        if (!cache_name(key)) continue;
        struct stat st;
        if (fstatat(store, key, &st, AT_SYMLINK_NOFOLLOW) || !S_ISREG(st.st_mode) ||
            st.st_uid != geteuid() || st.st_nlink != 1) continue;
        if (!record_file(list, key, st.st_mtime, (uint64_t)st.st_blocks * 512,
                         now - st.st_mtime > MAX_AGE)) { ok = 0; break; }
    }
    closedir(dir);
    return ok;
}

static int open_store(void) {
    /* OpenSSH Linux installations normally include OpenSSL. Absence of
     * libcrypto disables reuse, without adding a loader dependency. */
    void *lib = dlopen("libcrypto.so.3", RTLD_LAZY | RTLD_LOCAL);
    if (!lib) lib = dlopen("libcrypto.so.1.1", RTLD_LAZY | RTLD_LOCAL);
    if (lib) hash256 = (unsigned char *(*)(const unsigned char *, size_t, unsigned char *))
                        dlsym(lib, "SHA256");
    if (hash256) store = private_store();
    if (in_daily) {
        int mode = daily_mode == 1 ? LOCK_SH : LOCK_EX;
        return store >= 0 && !flock(store, mode | LOCK_NB);
    }
    if (store >= 0) {
        if (flock(store, LOCK_EX) || !make_space(0)) {
            close(store);
            store = -1;
        } else {
            flock(store, LOCK_UN);
        }
    }
    return store >= 0;
}

static unsigned char *read_blob(const unsigned char hash[32], uint32_t size) {
    if (!size) return NULL;
    char key[65];
    key_name(hash, key);
    int fd = openat(store, key, O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK);
    if (fd < 0) return NULL;
    struct stat st;
    unsigned char *bytes = NULL;
    if (!fstat(fd, &st) && S_ISREG(st.st_mode) && st.st_uid == geteuid() &&
        st.st_nlink == 1 && !(st.st_mode & 077) && st.st_size == size &&
        (in_daily || time(NULL) - st.st_mtime <= MAX_AGE)) {
        bytes = malloc(size);
        if (!bytes) fail("cannot allocate cached object");
        size_t used = 0;
        while (used < size) {
            ssize_t got = read(fd, bytes + used, size - used);
            if (got <= 0) break;
            used += (size_t)got;
        }
        if (used != size || !valid_digest(bytes, size, hash)) {
            free(bytes);
            bytes = NULL;
        } else if (!in_daily) {
            futimens(fd, NULL);
        }
    }
    close(fd);
    return bytes;
}

/* On ENOSPC or a read-only mount this job still runs from verified memory. */
static int store_blob(const Item *item, const unsigned char *bytes) {
    char key[65], tmp[39];
    key_name(item->hash, key);
    snprintf(tmp, sizeof(tmp), ".part-%.32s", key);
    if (!in_daily && flock(store, LOCK_EX)) return 0;
    int saved = 0;
    struct stat st;
    int safe = fstatat(store, key, &st, AT_SYMLINK_NOFOLLOW) == 0 ?
        (S_ISREG(st.st_mode) && st.st_uid == geteuid() && st.st_nlink == 1) : errno == ENOENT;
    if (safe && (in_daily || make_space((item->size + 4095u) & ~4095u))) {
        if (in_daily) unlinkat(store, tmp, 0);
        int fd = openat(store, tmp, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
        if (fd >= 0) {
            size_t used = 0;
            while (used < item->size) {
                ssize_t wrote = write(fd, bytes + used, item->size - used);
                if (wrote <= 0) break;
                used += (size_t)wrote;
            }
            if (!close(fd) && used == item->size && !renameat(store, tmp, store, key))
                saved = 1;
            if (!saved) unlinkat(store, tmp, 0);
        }
    }
    if (!in_daily) flock(store, LOCK_UN);
    return saved;
}

#endif

static void cache_init(Frame frame) {
    if (frame.id != 1 || frame.size || cache_ready) fail("invalid cache version");
    cache_ready = open_store();
    write_exact(cache_ready ? "SDVCACH1" : "SDVSKIP1", 8);
    flush();
}

/* Ordered copies from an independently validated parent. Gaps and tail are
 * read literally. The entire reconstructed object is verified again. */
static unsigned char *patch_blob(const Item *item, const unsigned char *base) {
    uint32_t n;
    read_exact(&n, sizeof(n));
    if (!n || n > MAX_SPANS) fail("invalid cache span count");
    unsigned char *out = malloc(item->size);
    if (!out) fail("cannot allocate cache patch");
    uint32_t pos = 0;
    for (uint32_t i = 0; i < n; i++) {
        Span span;
        read_exact(&span, sizeof(span));
        if (!span.length || span.src > item->base_size || span.length > item->base_size - span.src ||
            span.dst < pos || span.dst > item->size || span.length > item->size - span.dst)
            fail("invalid cache copy range");
        read_exact(out + pos, span.dst - pos);
        memcpy(out + span.dst, base + span.src, span.length);
        pos = span.dst + span.length;
    }
    read_exact(out + pos, item->size - pos);
    return out;
}

static void cache_batch(Frame frame) {
    if (!(in_daily ? daily_mode == 2 : cache_ready) || !frame.id ||
        frame.id > MAX_ITEMS || frame.size > MAX_BATCH)
        fail("invalid cache manifest");
    Item items[MAX_ITEMS];
    unsigned char status[MAX_ITEMS], *data[MAX_ITEMS] = {0};
    read_exact(items, sizeof(Item) * frame.id);
#ifdef _WIN32
    OVERLAPPED slot = {0};
    int reserved = -1;
#endif
    uint64_t total = 0;
    for (uint32_t i = 0; i < frame.id; ++i) {
        Item *item = &items[i];
        if (in_daily) {
            if (item->op != 'S' || item->offset || item->id) fail("invalid daily block");
        } else if (item->op == 'P') {
            Buffer *b = buffer(item->id);
            if (item->offset > b->size || item->size > b->size - item->offset)
                fail("cache block exceeds buffer");
        } else if (item->op != 'M' || item->offset || item->base_size ||
                   item->id >= MAX_KERNELS || kernels[item->id].module) {
            fail("invalid cache destination");
        }
        total += item->size > item->base_size ? item->size : item->base_size;
        if (!item->size || total > frame.size) fail("invalid cache object size");
        data[i] = read_blob(item->hash, item->size);
#ifdef _WIN32
        /* Warm requests never queue behind a network transfer. After a cold
         * miss, check again in case another GPU just published the object. */
        if (!in_daily && !data[i] && reserved < 0) {
            reserved = reserve_upload(items, frame.id, &slot);
            if (reserved) data[i] = read_blob(item->hash, item->size);
        }
#endif
        if (data[i]) status[i] = 1;
        else if ((data[i] = read_blob(item->base, item->base_size))) status[i] = 2;
        else status[i] = 0;
    }
    write_exact(status, frame.id);
    flush();
    uint32_t unsaved = 0;
    for (uint32_t i = 0; i < frame.id; ++i) {
        Item *item = &items[i];
        unsigned char *bytes = data[i];
        if (status[i] != 1) {
            if (!status[i]) {
                bytes = malloc(item->size);
                if (!bytes) fail("cannot allocate cache object");
                read_exact(bytes, item->size);
            } else {
                bytes = patch_blob(item, data[i]);
                free(data[i]);
            }
            if (!valid_digest(bytes, item->size, item->hash)) fail("cache upload checksum mismatch");
            if (!store_blob(item, bytes)) unsaved++;
        }
        if (item->op == 'P') {
            CUDA(cuMemcpyHtoD(buffer(item->id)->ptr + item->offset, bytes, item->size));
        } else if (item->op == 'M') {
            load_kernel((Frame){'M', item->id, item->size}, bytes);
        }
        free(bytes);
    }
#ifdef _WIN32
    if (reserved > 0) UnlockFileEx(writer, 0, 1, 0, &slot);
#endif
    Frame ack = {'B', unsaved, total};
    write_exact(&ack, sizeof(ack));
    flush();
}
