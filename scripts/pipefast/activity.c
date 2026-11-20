// CUPTI durations for this process, accumulated without saving a trace.
#include <cupti.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum counter { KERNEL_NS, COPY_NS, KERNELS, COPIES, COPY_BYTES, DROPPED, COUNTERS };
static uint64_t totals[COUNTERS];
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;

static void CUPTIAPI request(uint8_t **buffer, size_t *size, size_t *max_records) {
    *size = 1 << 20;
    *buffer = malloc(*size);
    if (!*buffer)
        *size = 0;
    *max_records = 0;
}

static void CUPTIAPI complete(CUcontext context, uint32_t stream, uint8_t *buffer,
                              size_t size, size_t valid) {
    (void)size;
    uint64_t values[COUNTERS] = {0};
    CUpti_Activity *record = NULL;
    CUptiResult result;
    while ((result = cuptiActivityGetNextRecord(buffer, valid, &record)) == CUPTI_SUCCESS) {
        if (record->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) {
            const CUpti_ActivityKernel13 *kernel = (const void *)record;
            if (kernel->start && kernel->end >= kernel->start) {
                values[KERNEL_NS] += kernel->end - kernel->start;
                values[KERNELS]++;
            } else {
                values[DROPPED]++;
            }
        } else if (record->kind == CUPTI_ACTIVITY_KIND_MEMCPY) {
            const CUpti_ActivityMemcpy7 *copy = (const void *)record;
            if (copy->start && copy->end >= copy->start) {
                values[COPY_NS] += copy->end - copy->start;
                values[COPY_BYTES] += copy->bytes;
                values[COPIES]++;
            } else {
                values[DROPPED]++;
            }
        }
    }
    size_t dropped = 0;
    if (cuptiActivityGetNumDroppedRecords(context, stream, &dropped) != CUPTI_SUCCESS ||
        (valid && result != CUPTI_ERROR_MAX_LIMIT_REACHED))
        dropped++;
    values[DROPPED] += dropped;
    pthread_mutex_lock(&lock);
    for (size_t i = 0; i < COUNTERS; i++)
        totals[i] += values[i];
    pthread_mutex_unlock(&lock);
    free(buffer);
}

int start_profile(void) {
    CUptiResult result = cuptiActivityRegisterCallbacks(request, complete);
    if (result == CUPTI_SUCCESS)
        result = cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
    if (result == CUPTI_SUCCESS)
        result = cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMCPY);
    return result;
}

int read_profile(uint64_t *out) {
    CUptiResult result = cuptiActivityFlushAll(0);
    pthread_mutex_lock(&lock);
    memcpy(out, totals, sizeof(totals));
    pthread_mutex_unlock(&lock);
    return result;
}
