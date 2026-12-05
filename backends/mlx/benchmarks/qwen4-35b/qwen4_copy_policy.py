"""Request-local prefix proposals shared by training and reference replay."""


def copy_candidate(history):
    for width in range(min(4, len(history)), 0, -1):
        suffix = history[-width:]
        successors = [
            history[start + width]
            for start in range(len(history) - width)
            if history[start : start + width] == suffix
        ]
        if successors:
            unanimous = len(set(successors)) == 1
            return successors[-1], 2 * (width - 1) + int(unanimous)
    return None, None


def released_copy(history):
    token, bucket = copy_candidate(history)
    return token if bucket is not None and (234 >> bucket) & 1 else None
