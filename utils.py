import time
import random
import psutil

def simulate_network_latency(base_ms, jitter_ms, bandwidth_mbps):
    # base_ms: base round-trip latency in ms
    # jitter_ms: +/- random jitter
    # bandwidth_mbps: not actively used for now, but could affect large payloads
    jitter = random.uniform(-jitter_ms, jitter_ms)
    delay = max(0.0, (base_ms + jitter) / 1000.0)
    time.sleep(delay)
    return delay

def device_compute_scale(scalar):
    # scalar between 0.1 (very slow) and 2.0 (fast)
    # We'll just return a multiplier to artificially inflate model latency
    return max(0.1, float(scalar))

def sample_system_metrics():
    mem = psutil.virtual_memory()
    cpu = psutil.cpu_percent(interval=0.1)
    return {
        "cpu_percent": cpu,
        "mem_total": mem.total,
        "mem_available": mem.available,
        "mem_percent": mem.percent,
    }
