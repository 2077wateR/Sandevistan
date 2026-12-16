/* Win32 implementation of the worker's optional block store. No Python,
 * SDK, OpenSSL or extra import library is needed on the remote computer. */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

static WCHAR directories[2][MAX_PATH];
static HANDLE writers[2];
#define directory directories[in_daily]
#define writer writers[in_daily]
static HANDLE algorithm;
static LONG (WINAPI *digest_bytes)(HANDLE, BYTE *, ULONG, BYTE *, ULONG, BYTE *, ULONG);

static unsigned char *windows_sha256(const unsigned char *data, size_t n, unsigned char *out) {
    return digest_bytes(algorithm, NULL, 0, (BYTE *)data, (ULONG)n, out, 32) == 0 ? out : NULL;
}

static int load_hash(void) {
    /* TinyCC ships kernel32.def but no bcrypt import library. */
    HMODULE lib = LoadLibraryExW(L"bcrypt.dll", NULL, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!lib) return 0;
    LONG (WINAPI *open_alg)(HANDLE *, LPCWSTR, LPCWSTR, ULONG);
    FARPROC open = GetProcAddress(lib, "BCryptOpenAlgorithmProvider");
    FARPROC digest = GetProcAddress(lib, "BCryptHash");
    if (!open || !digest) return 0;
    memcpy(&open_alg, &open, sizeof(open));
    memcpy(&digest_bytes, &digest, sizeof(digest));
    if (open_alg(&algorithm, L"SHA256", NULL, 0) != 0) return 0;
    hash256 = windows_sha256;
    return 1;
}

/* The LocalAppData profile supplies the inherited per-user ACL. Keep handles
 * without FILE_SHARE_DELETE on the directory chain until the one-shot worker
 * exits. A directory junction, file link or nonlocal profile disables reuse. */
static int private_store(void) {
    DWORD n = GetEnvironmentVariableW(L"LOCALAPPDATA", directory, MAX_PATH);
    if (n < 3 || n + (in_daily ? 130 : 98) >= MAX_PATH ||
        directory[1] != L':' || directory[2] != L'\\') return 0;
    WCHAR folder[50] = L"\\";
    if (in_daily) {
        for (size_t i = 0; daily_name[i]; ++i) folder[i+1] = (unsigned char)daily_name[i];
    }
    const WCHAR *parts[] = {L"", L"\\Sandevistan", in_daily ? folder : L"\\blocks-v1"};
    for (int i = 0; i < 3; ++i) {
        lstrcatW(directory, parts[i]);
        if (i && !CreateDirectoryW(directory, NULL) && GetLastError() != ERROR_ALREADY_EXISTS)
            return 0;
        HANDLE dir = CreateFileW(directory, FILE_READ_ATTRIBUTES, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                 NULL, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS |
                                 FILE_FLAG_OPEN_REPARSE_POINT, NULL);
        if (dir == INVALID_HANDLE_VALUE) return 0;
        BY_HANDLE_FILE_INFORMATION stat;
        if (!GetFileInformationByHandle(dir, &stat) ||
            !(stat.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) ||
            (stat.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT)) return 0;
    }
    lstrcatW(directory, L"\\");
    return 1;
}

static void object_path(WCHAR *out, const char *key) {
    lstrcpyW(out, directory);
    out += lstrlenW(out);
    while (*key) *out++ = (WCHAR)*key++;
    *out = 0;
}

static int regular_file(HANDLE h, BY_HANDLE_FILE_INFORMATION *info) {
    return GetFileType(h) == FILE_TYPE_DISK && GetFileInformationByHandle(h, info) &&
        info->nNumberOfLinks == 1 &&
        !(info->dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT));
}

static int safe_destination(const WCHAR *path, int allow_missing) {
    HANDLE file = CreateFileW(path, FILE_READ_ATTRIBUTES, FILE_SHARE_READ | FILE_SHARE_WRITE |
                              FILE_SHARE_DELETE, NULL, OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT, NULL);
    if (file == INVALID_HANDLE_VALUE) return allow_missing && GetLastError() == ERROR_FILE_NOT_FOUND;
    BY_HANDLE_FILE_INFORMATION info;
    int safe = regular_file(file, &info);
    CloseHandle(file);
    return safe;
}

static int remove_cached(const char *key) {
    WCHAR path[MAX_PATH];
    object_path(path, key);
    return safe_destination(path, 0) && DeleteFileW(path);
}

static int64_t seconds(FILETIME time) {
    return (((uint64_t)time.dwHighDateTime << 32) | time.dwLowDateTime) / 10000000;
}

static int scan_store(Listing *list) {
    WCHAR pattern[MAX_PATH];
    object_path(pattern, "*");
    WIN32_FIND_DATAW file;
    HANDLE scan = FindFirstFileW(pattern, &file);
    if (scan == INVALID_HANDLE_VALUE) return GetLastError() == ERROR_FILE_NOT_FOUND;
    FILETIME now;
    GetSystemTimeAsFileTime(&now);
    int ok = 1;
    do {
        if (file.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT)) continue;
        int count = lstrlenW(file.cFileName);
        if (count != 64 && count != 38) continue;
        char key[65];
        /* Non-ASCII names must never alias a digest under a lossy conversion. */
        for (int i = 0; i < count; i++)
            key[i] = file.cFileName[i] < 128 ? (char)file.cFileName[i] : '?';
        key[count] = 0;
        if (!cache_name(key)) continue;
        uint64_t bytes = ((uint64_t)file.nFileSizeHigh << 32) | file.nFileSizeLow;
        int64_t used = seconds(file.ftLastWriteTime);
        if (!record_file(list, key, used, (bytes + 4095) & ~UINT64_C(4095),
                         seconds(now) - used > MAX_AGE)) { ok = 0; break; }
    } while (FindNextFileW(scan, &file));
    ok = ok && GetLastError() == ERROR_NO_MORE_FILES;
    FindClose(scan);
    return ok;
}

static int lock_store(void) {
    OVERLAPPED offset = {0};
    return LockFileEx(writer, LOCKFILE_EXCLUSIVE_LOCK, 0, 1, 0, &offset);
}

static void unlock_store(void) {
    OVERLAPPED offset = {0};
    UnlockFileEx(writer, 0, 1, 0, &offset);
}

/* Two GPUs on one Windows account can both observe the same cold manifest.
 * Reserve a different byte of .lock for that batch, leaving byte 0 available
 * for atomic publication and eviction. A failed or slow publisher must not
 * prevent the second worker from requesting its own verified copy. */
static int reserve_upload(const Item *items, uint32_t count, OVERLAPPED *slot) {
    const Item *key = items;
    for (uint32_t i = 0; i < count; i++) {
        if (items[i].op == 'P') { key = &items[i]; break; }
    }
    memcpy(&slot->Offset, key->hash, sizeof(DWORD));
    slot->OffsetHigh = 1;
    DWORD start = GetTickCount();
    for (;;) {
        if (LockFileEx(writer, LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY,
                       0, 1, 0, slot)) return 1;
        if (GetLastError() != ERROR_LOCK_VIOLATION || GetTickCount() - start >= 30000) return 0;
        Sleep(25);
    }
}

static int open_store(void) {
    if ((!hash256 && !load_hash()) || !private_store()) return 0;
    WCHAR path[MAX_PATH];
    object_path(path, ".lock");
    writer = CreateFileW(path, GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                         NULL, OPEN_ALWAYS, FILE_FLAG_OPEN_REPARSE_POINT, NULL);
    BY_HANDLE_FILE_INFORMATION info;
    if (writer == INVALID_HANDLE_VALUE || !regular_file(writer, &info)) return 0;
    if (in_daily) {
        OVERLAPPED offset = {0};
        DWORD flags = LOCKFILE_FAIL_IMMEDIATELY;
        if (daily_mode != 1) flags |= LOCKFILE_EXCLUSIVE_LOCK;
        return LockFileEx(writer, flags, 0, 1, 0, &offset);
    }
    if (!lock_store()) return 0;
    int ok = make_space(0);
    unlock_store();
    return ok;
}

static unsigned char *read_blob(const unsigned char hash[32], uint32_t size) {
    if (!size) return NULL;
    char key[65];
    WCHAR path[MAX_PATH];
    key_name(hash, key);
    object_path(path, key);
    HANDLE file = CreateFileW(path, GENERIC_READ | FILE_WRITE_ATTRIBUTES, FILE_SHARE_READ |
                              FILE_SHARE_WRITE | FILE_SHARE_DELETE, NULL, OPEN_EXISTING,
                              FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_SEQUENTIAL_SCAN, NULL);
    if (file == INVALID_HANDLE_VALUE) return NULL;
    BY_HANDLE_FILE_INFORMATION info;
    FILETIME now;
    GetSystemTimeAsFileTime(&now);
    unsigned char *bytes = NULL;
    if (regular_file(file, &info) && !info.nFileSizeHigh && info.nFileSizeLow == size &&
        (in_daily || seconds(now) - seconds(info.ftLastWriteTime) <= MAX_AGE)) {
        bytes = malloc(size);
        if (!bytes) fail("cannot allocate cached object");
        DWORD count;
        if (!ReadFile(file, bytes, size, &count, NULL) || count != size || !valid_digest(bytes, size, hash)) {
            free(bytes);
            bytes = NULL;
        } else if (!in_daily) {
            SetFileTime(file, NULL, NULL, &now);
        }
    }
    CloseHandle(file);
    return bytes;
}

static int store_blob(const Item *item, const unsigned char *bytes) {
    char key[65], tmp[39] = ".part-";
    WCHAR path[MAX_PATH], part[MAX_PATH];
    key_name(item->hash, key);
    memcpy(tmp + 6, key, 32);
    object_path(path, key);
    object_path(part, tmp);
    if (!in_daily && !lock_store()) return 0;
    int saved = 0;
    if (safe_destination(path, 1) && (in_daily || make_space((item->size + 4095u) & ~4095u))) {
        if (in_daily) remove_cached(tmp);
        HANDLE file = CreateFileW(part, GENERIC_WRITE, 0, NULL, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, NULL);
        if (file != INVALID_HANDLE_VALUE) {
            DWORD count;
            int wrote = WriteFile(file, bytes, item->size, &count, NULL) && count == item->size;
            if (CloseHandle(file) && wrote && MoveFileExW(part, path, MOVEFILE_REPLACE_EXISTING))
                saved = 1;
            if (!saved) DeleteFileW(part);
        }
    }
    if (!in_daily) unlock_store();
    return saved;
}
