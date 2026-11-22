import os
n = 0
for root in ("/root/autodl-tmp/model", "/root/autodl-tmp/Edge0-145B-vllm", "/root/autodl-tmp/uv-cache", "/root/autodl-tmp/stage", "/root/autodl-tmp/prof"):
    for d, _, fs in os.walk(root):
        for f in fs:
            try:
                fd = os.open(os.path.join(d, f), os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd); n += 1
            except Exception:
                pass
print("fadvised", n)
