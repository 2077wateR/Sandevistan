/* One trusted controller per process. The SSH channel carries little-endian
 * frames. No listening socket, Python, or CUDA toolkit. Only an explicit
 * cache request permits access to the private, content-addressed store.
 * Compile on the controller against cuda.h and the NVIDIA driver ABI.
 */
#ifndef _WIN32
#define _POSIX_C_SOURCE 200809L
#endif
#include <cuda.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

#if __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "The CUDA grid worker requires a little-endian host"
#endif

enum { MAX_BUFFERS = 4096, MAX_KERNELS = 512, MAX_ARGS = 512, CHUNK = 1 << 20 };
typedef struct { uint32_t op, id; uint64_t size; } Frame;
typedef struct { CUdeviceptr ptr; uint64_t size; } Buffer;
typedef struct { CUmodule module; CUfunction fn; uint32_t threads, shared; } Kernel;
typedef struct {
    char magic[8];
    uint32_t sm, driver, ordinal, multiprocessors;
    uint64_t free_bytes, total_bytes;
    char name[128];
} Hello;
_Static_assert(sizeof(Frame) == 16 && sizeof(Hello) == 168 && sizeof(size_t) == 8,
               "Unsupported CUDA grid worker ABI");

static Buffer buffers[MAX_BUFFERS];
static Kernel kernels[MAX_KERNELS];
static unsigned char staging[CHUNK];

static void abort_worker(void) {
    /* The other thread can be blocked inside stdio. Never wait for its
     * stream lock or flush a partial response on a protocol/CUDA error. */
    fflush(stderr);
    _Exit(1);
}

static void fail(const char *message) {
    fprintf(stderr, "CUDA grid worker: %s\n", message);
    abort_worker();
}

static void check(CUresult rc, const char *call) {
    if (rc == CUDA_SUCCESS) return;
    const char *name = NULL, *why = NULL;
    cuGetErrorName(rc, &name);
    cuGetErrorString(rc, &why);
    fprintf(stderr, "CUDA grid worker: %s: %s (%s)\n", call,
            name ? name : "unknown CUDA error", why ? why : "no details");
    abort_worker();
}
#define CUDA(call) check((call), #call)

static void read_exact(void *target, size_t size) {
    if (fread(target, 1, size, stdin) != size) fail("truncated input");
}

static void write_exact(const void *source, size_t size) {
    if (fwrite(source, 1, size, stdout) != size) fail("cannot write response");
}

static void flush(void) {
    if (fflush(stdout) != 0) fail("cannot flush response");
}

static Buffer *buffer(uint64_t id) {
    if (id >= MAX_BUFFERS || !buffers[id].ptr) fail("unknown buffer");
    return &buffers[id];
}

/* A bulk request is completely read before the first reply. A write to a
 * full SSH pipe can otherwise block a peer still sending the next launch. */
typedef struct { const unsigned char *next; size_t left; } Cursor;

static void consume(Cursor *src, void *target, size_t size) {
    if (!src) {
        read_exact(target, size);
        return;
    }
    if (size > src->left) fail("truncated bulk command");
    memcpy(target, src->next, size);
    src->next += size;
    src->left -= size;
}

static void transfer(Frame frame, Cursor *src) {
    Buffer *b = buffer(frame.id);
    if (!frame.size || frame.size > b->size) fail("transfer exceeds buffer");
    if (frame.op == 'R') write_exact(&frame, sizeof(frame));
    for (size_t offset = 0; offset < frame.size; ) {
        size_t amount = frame.size - offset;
        if (amount > CHUNK) amount = CHUNK;
        if (frame.op == 'W') {
            consume(src, staging, amount);
            CUDA(cuMemcpyHtoD(b->ptr + offset, staging, amount));
        } else {
            CUDA(cuMemcpyDtoH(staging, b->ptr + offset, amount));
            write_exact(staging, amount);
        }
        offset += amount;
    }
    if (!src && frame.op == 'R') flush();
}

static void load_kernel(Frame frame, const void *cached) {
    if (frame.id >= MAX_KERNELS || kernels[frame.id].module ||
        !frame.size || frame.size > (64u << 20)) fail("invalid kernel frame");
    Kernel *k = &kernels[frame.id];
    char name[256];
    read_exact(name, sizeof(name));
    read_exact(&k->threads, sizeof(k->threads));
    read_exact(&k->shared, sizeof(k->shared));
    if (name[255] || !k->threads || k->threads > 1024 || k->shared > (1u << 20))
        fail("invalid kernel metadata");
    void *image = NULL;
    if (!cached) {
        image = malloc(frame.size);
        if (!image) fail("cannot allocate module");
        read_exact(image, frame.size);
    }
    CUDA(cuModuleLoadData(&k->module, cached ? cached : image));
    free(image);
    CUDA(cuModuleGetFunction(&k->fn, k->module, name));
    if (k->shared > 48u * 1024)
        CUDA(cuFuncSetAttribute(k->fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, (int)k->shared));
}

#include "_cuda_cache.h"
#include "_cuda_market.h"

static void launch(Frame frame, Cursor *src) {
    if (frame.id >= MAX_KERNELS || !kernels[frame.id].fn || frame.size > MAX_ARGS)
        fail("invalid launch frame");
    Kernel *k = &kernels[frame.id];
    uint32_t x, y, z;
    consume(src, &x, sizeof(x));
    consume(src, &y, sizeof(y));
    consume(src, &z, sizeof(z));
    if (!x || !y || !z || y > 65535 || z > 65535) fail("invalid grid");
    uint64_t values[MAX_ARGS];
    void *args[MAX_ARGS];
    for (size_t i = 0; i < frame.size; ++i) {
        uint64_t kind, value;
        consume(src, &kind, sizeof(kind));
        consume(src, &value, sizeof(value));
        /* Tag zero carries scalar bits, other tags carry one plus byte offset. */
        if (kind && kind > buffer(value)->size) fail("invalid buffer offset");
        values[i] = kind ? buffer(value)->ptr + (kind - 1) : value;
        args[i] = &values[i];
    }
    CUDA(cuLaunchKernel(k->fn, x, y, z, k->threads, 1, 1, k->shared, NULL, args, NULL));
}

static void clear_buffer(Frame frame) {
    Buffer *b = buffer(frame.id);
    CUDA(cuMemsetD8Async(b->ptr, 0, b->size, NULL));
}

#include "_cuda_pipeline.h"

static void bulk(Packet *packet) {
    Frame request = packet->frame;
    unsigned char *data = packet->data;
    uint32_t count = request.id & 0xffff, sequence = request.id & 0xffff0000u;
    int staged = request.op == 'S' && use_io();
    if (request.op == 'S' && !staged) pipeline_stats.synchronous += count;
    Cursor payload = {data, request.size};
    /* Right-align the commands in the second half. An identical suffix
     * (typically the scoring launches and reads) stays in place. */
    unsigned char *end = data + 2 * request.size;
    size_t previous = 0, remaining = 4 << 20;
    for (uint32_t i = 0; i < count; ++i) {
        IOSlot *slot = staged ? &io.slots[i % 2] : NULL;
        uint32_t prefix, suffix;
        consume(&payload, &prefix, sizeof(prefix));
        consume(&payload, &suffix, sizeof(suffix));
        size_t length = (size_t)prefix + suffix;
        if (suffix > previous || length > request.size || length > remaining)
            fail("invalid bulk command length");
        remaining -= length;
        previous = length;
        consume(&payload, end - length, prefix);
        Cursor commands = {end - length, length};
        uint32_t reads = 0, launches = 0;
        while (commands.left) {
            Frame f;
            consume(&commands, &f, sizeof(f));
            if (f.op == 'R' && launches && reads < MAX_READS) {
                if (slot) stage_result(slot, f, reads);
                else transfer(f, &commands);
                ++reads;
            } else if (f.op == 'K' && !reads) {
                launch(f, &commands);
                ++launches;
            } else if (f.op == 'W' && !launches) {
                if (slot) stage_input(slot, f, &commands);
                else transfer(f, &commands);
            } else if (f.op == 'Z' && !launches && !f.size) {
                clear_buffer(f);
            } else {
                fail("invalid bulk operation");
            }
        }
        if (!reads || (i + 1 == count && payload.left)) fail("invalid bulk results");
        Frame done = {'P', sequence | i, reads};
        if (slot) {
            stage_download(slot, done);
            if (i) {
                IOSlot *prior = &io.slots[(i - 1) % 2];
                CUresult status = cuEventQuery(prior->computed);
                if (status == CUDA_ERROR_NOT_READY) ++pipeline_stats.queued_ahead;
                else CUDA(status);
                emit_slot(prior);
            }
        } else {
            write_exact(&done, sizeof(done));
            flush();
        }
    }
    if (staged) emit_slot(&io.slots[(count - 1) % 2]);
    free(data);
}

int main(void) {
#ifdef _WIN32
    /* The Windows CRT otherwise translates newlines and treats 0x1a as EOF. */
    if (_setmode(_fileno(stdin), _O_BINARY) == -1 || _setmode(_fileno(stdout), _O_BINARY) == -1)
        fail("cannot select binary SSH pipes");
#endif
    Hello hello = {.magic = {'S','D','V','C','U','D','A','3'}};
    read_exact(&hello.ordinal, sizeof(hello.ordinal));
    CUdevice device;
    CUcontext context;
    int major, minor, sms, driver;
    CUDA(cuInit(0));
    CUDA(cuDeviceGet(&device, (int)hello.ordinal));
    CUDA(cuDevicePrimaryCtxRetain(&context, device));
    CUDA(cuCtxSetCurrent(context));
    CUDA(cuDeviceGetName(hello.name, sizeof(hello.name), device));
    CUDA(cuDriverGetVersion(&driver));
    CUDA(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device));
    CUDA(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device));
    CUDA(cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device));
    CUDA(cuMemGetInfo(&hello.free_bytes, &hello.total_bytes));
    hello.sm = (uint32_t)(major * 10 + minor);
    hello.driver = (uint32_t)driver;
    hello.multiprocessors = (uint32_t)sms;
    write_exact(&hello, sizeof(hello));
    flush();

    for (;;) {
        Frame frame;
        read_exact(&frame, sizeof(frame));
        if (frame.op == 'S') {
            receive_packet(frame, context);
            continue;
        }
        join_packet(0);
        switch (frame.op) {
        case 'U': {
            /* Studio checks the selected device before sending any panels. */
            CUuuid identity;
            CUDA(cuDeviceGetUuid_v2(&identity, device));
            write_exact(identity.bytes, sizeof(identity.bytes));
            flush();
            break;
        }
        case 'D':
            /* One SSH session can serve several independent GPU programs. */
            CUDA(cuCtxSynchronize());
            release_io();
            for (size_t i = 0; i < MAX_BUFFERS; ++i)
                if (buffers[i].ptr) CUDA(cuMemFree(buffers[i].ptr));
            for (size_t i = 0; i < MAX_KERNELS; ++i)
                if (kernels[i].module) CUDA(cuModuleUnload(kernels[i].module));
            memset(buffers, 0, sizeof(buffers));
            memset(kernels, 0, sizeof(kernels));
            CUDA(cuMemGetInfo(&hello.free_bytes, &hello.total_bytes));
            write_exact(&hello.free_bytes, sizeof(hello.free_bytes));
            flush();
            break;
        case 'A':
            if (frame.id >= MAX_BUFFERS || buffers[frame.id].ptr || !frame.size ||
                frame.size > hello.total_bytes) fail("invalid allocation");
            CUDA(cuMemAlloc(&buffers[frame.id].ptr, frame.size));
            buffers[frame.id].size = frame.size;
            break;
        case 'W': case 'R': transfer(frame, NULL); break;
        case 'Z': clear_buffer(frame); break;
        case 'M': load_kernel(frame, NULL); break;
        case 'C': cache_init(frame); break;
        case 'B': cache_batch(frame); break;
        case 'I': case 'Y': case 'V': case 'G': case 'L': daily_request(frame); break;
        case 'K': launch(frame, NULL); break;
        case 'P': receive_packet(frame, context); break;
        case 'T':
            write_exact(&pipeline_stats, sizeof(pipeline_stats));
            flush();
            break;
        case 'Q':
            CUDA(cuCtxSynchronize());
            release_io();
            CUDA(cuDevicePrimaryCtxRelease(device));
            return 0;
        default: fail("unknown operation");
        }
    }
}
