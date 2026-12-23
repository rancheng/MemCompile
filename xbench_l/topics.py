from xbench_l.fetch import forum

# Chosen from each forum's quarterly top list, in this order. Alternatives last.
GROUPS = [
    (
        "rust",
        5,
        "Memory layout and references",
        [143083, 143320, 143927, 143552, 143745, 143868, 144312, 144137],
    ),
    (
        "julia",
        60,
        "Numerical, graphics and accelerator packages",
        [143062, 139500, 140344, 139841, 143088, 143822, 139485, 143139],
    ),
    (
        "internals",
        13,
        "Standard library API design",
        [24732, 24830, 24653, 24846, 24837, 24682, 24616, 24739],
    ),
    (
        "internals",
        21,
        "Language proposals for types, traits and conversions",
        [24683, 24627, 24623, 24805, 24863, 24648, 24701, 24690],
    ),
    (
        "python",
        23,
        "CPython releases and distribution",
        [109415, 109466, 109296, 109678, 110530, 109821, 109937, 110477],
    ),
    (
        "nix",
        8,
        "Package builds, stores and CI",
        [80112, 80984, 80541, 80315, 81716, 80615, 81687, 81400],
    ),
]


def topic(site, num):
    data, stamp = forum(site, f"/t/{num}.json")
    stream = data["post_stream"]
    posts = stream["posts"][:]
    pending = [i for i in stream["stream"] if i not in {p["id"] for p in posts}]
    for start in range(0, len(pending), 20):
        query = "&".join("post_ids[]=" + str(i) for i in pending[start : start + 20])
        more, stamp = forum(site, f"/t/{num}/posts.json?" + query)
        posts.extend(more["post_stream"]["posts"])
    return data, posts, stamp


if __name__ == "__main__":
    for site, cat, _, ids in GROUPS:
        for num in ids[:7]:
            data, posts, stamp = topic(site, num)
            print(
                site,
                num,
                len(posts),
                len(data["post_stream"]["stream"]),
                data["category_id"],
                flush=True,
            )
