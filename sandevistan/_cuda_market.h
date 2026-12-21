/* Studio daily snapshots. One private, immutable block set per saved profile.
 * The session holds a shared reader or an exclusive synchronization lock.
 * Blocks are atomically replaced. Only an explicit clear or an acknowledged,
 * verified manifest may remove them. No client-supplied paths. */
enum { DAILY_READ = 1, DAILY_WRITE = 2, DAILY_CLEAR = 3, MAX_DAILY = 4096 };
typedef struct { unsigned char hash[32]; uint32_t size; } DailyBlock;
typedef struct {
    DailyBlock block;
    uint32_t start, length;
    unsigned char digest[32];
} DailySlice;
_Static_assert(sizeof(DailyBlock) == 36 && sizeof(DailySlice) == 76, "Invalid daily ABI");
static char (*verified)[65];
static size_t verified_count;

static void daily_open(Frame frame) {
    if (daily_mode || frame.size != 16 || frame.id < DAILY_READ || frame.id > DAILY_CLEAR)
        fail("invalid daily snapshot request");
    unsigned char slot[32] = {0};
    char key[65];
    read_exact(slot, 16);
    key_name(slot, key);
    snprintf(daily_name, sizeof(daily_name), "daily-v1-%.32s", key);
    daily_mode = (int)frame.id;
    if (!open_store()) daily_mode = 0;
    write_exact(daily_mode ? "SDVDAY01" : "SDVBUSY1", 8);
    flush();
}

static int compare_keys(const void *a, const void *b) {
    return strcmp((const char *)a, (const char *)b);
}

static void daily_verify(Frame frame) {
    if (daily_mode == DAILY_CLEAR || !frame.id || frame.id > MAX_DAILY ||
        frame.size != sizeof(DailyBlock) * frame.id) fail("invalid daily manifest");
    DailyBlock *items = malloc(frame.size);
    free(verified);
    verified_count = 0;
    verified = calloc(frame.id, sizeof(*verified));
    if (!items || !verified) fail("cannot allocate daily manifest");
    read_exact(items, frame.size);
    for (uint32_t i = 0; i < frame.id; ++i) {
        if (!items[i].size || items[i].size > MAX_BATCH) fail("invalid daily block size");
        unsigned char *bytes = read_blob(items[i].hash, items[i].size);
        if (!bytes) break;
        free(bytes);
        key_name(items[i].hash, verified[i]);
        verified_count++;
    }
    free(items);
    int ok = verified_count == frame.id;
    if (!ok) verified_count = 0;
    else qsort(verified, verified_count, sizeof(*verified), compare_keys);
    write_exact(ok ? "VERIFIED" : "DAMAGED!", 8);
    flush();
}

static void daily_prune(Frame frame) {
    if (frame.size || frame.id != (uint32_t)daily_mode ||
        !(daily_mode == DAILY_CLEAR || (daily_mode == DAILY_WRITE && verified_count)))
        fail("unconfirmed daily cleanup");
    Listing list = {0};
    int ok = scan_store(&list);
    if (ok) {
        for (size_t i = 0; i < list.n; ++i) {
            const char *key = list.items[i].key;
            if (verified_count && bsearch(key, verified, verified_count, sizeof(*verified), compare_keys))
                continue;
            if (!remove_cached(key)) ok = 0;
        }
    }
    free(list.items);
    write_exact(ok ? "CLEANED!" : "PARTIAL!", 8);
    flush();
}

static void daily_load(Frame frame) {
    if (daily_mode != DAILY_READ || !frame.size || frame.size > MAX_DAILY)
        fail("invalid daily panel request");
    Buffer *dst = buffer(frame.id);
    uint64_t offset = 0;
    for (size_t i = 0; i < frame.size; ++i) {
        DailySlice part;
        read_exact(&part, sizeof(part));
        if (!part.length || part.block.size > MAX_BATCH || part.start > part.block.size ||
            part.length > part.block.size - part.start || part.length > dst->size - offset)
            fail("invalid daily slice");
        unsigned char *bytes = read_blob(part.block.hash, part.block.size);
        /* The second digest comes from the exact, date-aligned controller
         * tensor. Even a valid block from an incorrect window must fail. */
        if (!bytes || !valid_digest(bytes + part.start, part.length, part.digest))
            fail("daily snapshot checksum mismatch");
        CUDA(cuMemcpyHtoD(dst->ptr + offset, bytes + part.start, part.length));
        free(bytes);
        offset += part.length;
    }
    if (offset != dst->size) fail("incomplete daily panel");
}

static void daily_request(Frame frame) {
    if (!daily_mode && frame.op != 'I') fail("daily store not opened");
    in_daily = 1;
    switch (frame.op) {
    case 'I': daily_open(frame); break;
    case 'Y': verified_count = 0; cache_batch(frame); break;
    case 'V': daily_verify(frame); break;
    case 'G': daily_prune(frame); break;
    case 'L': daily_load(frame); break;
    default: fail("unknown daily request");
    }
    in_daily = 0;
}
