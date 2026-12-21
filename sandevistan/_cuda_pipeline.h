/* Bounded device I/O for ordered Studio programs. Only parameters and final
 * results pass through the slots. All kernels still use the existing buffers
 * and execute in order on the same compute stream, including fixed producers. */
#ifndef _WIN32
#include <pthread.h>
#include <time.h>
#endif

enum { SLOT_BYTES = 2 << 20, MAX_READS = 32 };
typedef struct {
    unsigned char *host;
    CUdeviceptr scratch;
    CUevent uploaded, computed, downloaded;
    Frame frames[MAX_READS], ack;
    size_t inputs, outputs;
} IOSlot;

static struct {
    CUstream upload, download;
    IOSlot slots[2];
    int enabled;
} io;

/* Cumulative per connection. Only the execution thread updates the GPU
 * counters. The input thread reads them after joining the execution thread. */
static struct {
    uint64_t packets, prefetched, batches, queued_ahead, synchronous, inline_packets;
} pipeline_stats;

static void release_io(void) {
    for (int i = 0; i < 2; ++i) {
        IOSlot *s = &io.slots[i];
        if (s->downloaded) CUDA(cuEventDestroy(s->downloaded));
        if (s->computed) CUDA(cuEventDestroy(s->computed));
        if (s->uploaded) CUDA(cuEventDestroy(s->uploaded));
        if (s->scratch) CUDA(cuMemFree(s->scratch));
        if (s->host) CUDA(cuMemFreeHost(s->host));
    }
    if (io.upload) CUDA(cuStreamDestroy(io.upload));
    if (io.download) CUDA(cuStreamDestroy(io.download));
    memset(&io, 0, sizeof(io));
}

static CUresult allocate_io(void) {
    /* Failure to reserve the optional slots must not invalidate a program
     * that otherwise fits. Never hide an execution error from a prior launch. */
    CUresult rc;
    size_t available, total;
    CUDA(cuMemGetInfo(&available, &total));
    if (available < 2 * SLOT_BYTES + (16 << 20)) return CUDA_ERROR_OUT_OF_MEMORY;
    if ((rc = cuStreamCreate(&io.upload, CU_STREAM_NON_BLOCKING)) != CUDA_SUCCESS) return rc;
    if ((rc = cuStreamCreate(&io.download, CU_STREAM_NON_BLOCKING)) != CUDA_SUCCESS) return rc;
    for (int i = 0; i < 2; ++i) {
        IOSlot *s = &io.slots[i];
        if ((rc = cuMemAlloc(&s->scratch, SLOT_BYTES)) != CUDA_SUCCESS) return rc;
        if ((rc = cuMemAllocHost((void **)&s->host, SLOT_BYTES)) != CUDA_SUCCESS) return rc;
        if ((rc = cuEventCreate(&s->uploaded, CU_EVENT_DISABLE_TIMING)) != CUDA_SUCCESS) return rc;
        if ((rc = cuEventCreate(&s->computed, CU_EVENT_DISABLE_TIMING)) != CUDA_SUCCESS) return rc;
        if ((rc = cuEventCreate(&s->downloaded, CU_EVENT_DISABLE_TIMING)) != CUDA_SUCCESS) return rc;
    }
    return CUDA_SUCCESS;
}

static int use_io(void) {
    if (!io.enabled) {
        CUresult rc = allocate_io();
        if (rc == CUDA_ERROR_OUT_OF_MEMORY || rc == CUDA_ERROR_NOT_SUPPORTED) {
            release_io();
            io.enabled = -1;
        } else {
            CUDA(rc);
            io.enabled = 1;
        }
    }
    return io.enabled > 0;
}

static void stage_input(IOSlot *s, Frame frame, Cursor *src) {
    Buffer *b = buffer(frame.id);
    if (!frame.size || frame.size > b->size || frame.size > SLOT_BYTES - s->inputs)
        fail("invalid pipeline upload");
    size_t off = s->inputs;
    consume(src, s->host + off, frame.size);
    CUDA(cuMemcpyHtoDAsync(s->scratch + off, s->host + off, frame.size, io.upload));
    CUDA(cuEventRecord(s->uploaded, io.upload));
    CUDA(cuStreamWaitEvent(NULL, s->uploaded, 0));
    CUDA(cuMemcpyDtoDAsync(b->ptr, s->scratch + off, frame.size, NULL));
    s->inputs += frame.size;
}

static void stage_result(IOSlot *s, Frame frame, unsigned index) {
    Buffer *b = buffer(frame.id);
    size_t off = s->inputs + s->outputs;
    if (!frame.size || frame.size > b->size || frame.size > SLOT_BYTES - off)
        fail("invalid pipeline download");
    /* Snapshot before another kernel can overwrite this result. A single
     * packed D2H copy can then run alongside the next compute batch. */
    CUDA(cuMemcpyDtoDAsync(s->scratch + off, b->ptr, frame.size, NULL));
    s->frames[index] = frame;
    s->outputs += frame.size;
}

static void stage_download(IOSlot *s, Frame ack) {
    s->ack = ack;
    CUDA(cuEventRecord(s->computed, NULL));
    CUDA(cuStreamWaitEvent(io.download, s->computed, 0));
    CUDA(cuMemcpyDtoHAsync(s->host + s->inputs, s->scratch + s->inputs, s->outputs, io.download));
    CUDA(cuEventRecord(s->downloaded, io.download));
    ++pipeline_stats.batches;
}

static void emit_slot(IOSlot *s) {
    CUDA(cuEventSynchronize(s->downloaded));
    const unsigned char *bytes = s->host + s->inputs;
    for (size_t i = 0; i < s->ack.size; ++i) {
        write_exact(&s->frames[i], sizeof(Frame));
        write_exact(bytes, s->frames[i].size);
        bytes += s->frames[i].size;
    }
    write_exact(&s->ack, sizeof(Frame));
    flush();
    s->inputs = s->outputs = 0;
}

/* The input thread can read one more packet while CUDA and stdout are busy.
 * A join is mandatory before changing any bindings, reading stats or executing
 * the next packet. There is always exactly one writer and one CUDA issuer. */
typedef struct {
    Frame frame;
    unsigned char *data;
    CUcontext context;
    uint64_t finished;
} Packet;

static Packet active_packet;
static int executing;
static void bulk(Packet *packet);

static uint64_t ticks(void) {
#ifdef _WIN32
    LARGE_INTEGER counter;
    if (!QueryPerformanceCounter(&counter)) fail("cannot read worker clock");
    return (uint64_t)counter.QuadPart;
#else
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t)) fail("cannot read worker clock");
    return (uint64_t)t.tv_sec * 1000000000 + t.tv_nsec;
#endif
}

#ifdef _WIN32
static HANDLE executor;
static DWORD WINAPI execute_packet(LPVOID arg) {
#else
static pthread_t executor;
static void *execute_packet(void *arg) {
#endif
    Packet *p = arg;
    CUDA(cuCtxSetCurrent(p->context));
    bulk(p);
    p->finished = ticks();
    CUDA(cuCtxSetCurrent(NULL));
    return 0;
}

static void join_packet(uint64_t received) {
    if (!executing) return;
#ifdef _WIN32
    if (WaitForSingleObject(executor, INFINITE) != WAIT_OBJECT_0 || !CloseHandle(executor))
        fail("cannot join worker thread");
#else
    if (pthread_join(executor, NULL)) fail("cannot join worker thread");
#endif
    if (received && received < active_packet.finished) ++pipeline_stats.prefetched;
    executing = 0;
}

static void receive_packet(Frame frame, CUcontext context) {
    const uint32_t count = frame.op == 'S' ? frame.id & 0xffff : frame.id;
    if (!count || count > 256 || !frame.size || frame.size > (4 << 20))
        fail("invalid bulk request");
    unsigned char *data = malloc(2 * frame.size);
    if (!data) fail("cannot allocate bulk request");
    read_exact(data, frame.size);
    join_packet(ticks());
    active_packet.frame = frame;
    active_packet.data = data;
    active_packet.context = context;
    if (frame.op == 'S') {
        ++pipeline_stats.packets;
#ifdef _WIN32
        executor = CreateThread(NULL, 0, execute_packet, &active_packet, 0, NULL);
        executing = executor != NULL;
#else
        executing = pthread_create(&executor, NULL, execute_packet, &active_packet) == 0;
#endif
        if (executing) return;
        ++pipeline_stats.inline_packets;
    }
    bulk(&active_packet);
}
