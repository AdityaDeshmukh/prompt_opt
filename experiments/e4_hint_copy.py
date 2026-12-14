"""E4: how often a logged training example copies its hint.

Reads the example lines that tst_score.py prints during training
("<k> | <hint> | <article> | <output> | Lambda: x | ..."; every print_every
steps, print_examples articles) and counts, per arm and range of lambda, the
examples whose output has at least half of its words in the hint. A hint that
contains a newline splits its record over two lines; those are joined.

The logged output is the one with the highest brevity among those that meet
the floor (or an arbitrary one when none of those is shorter than L_max), so
the counts lean toward short outputs. They describe training, not the test set.

usage: python experiments/e4_hint_copy.py [--from-step 2000] [--show] \
           ARM=log1.out[,log2.out ...] [ARM=...]
"""
import collections
import re
import sys


def words(s):
    return re.findall(r"[a-z0-9]+", s.lower())


def records(path):
    """Yield (step, hint, output, lambda) for each example line of one log."""
    step, prev = 0, ""
    for line in open(path, errors="replace"):
        m = re.match(r"Step: (\d+)", line)
        if m:
            step, prev = int(m.group(1)), ""
            continue
        if "| Lambda:" not in line:
            prev = line.rstrip("\n") if re.match(r"\d+ \| ", line) else ""
            continue
        if not re.match(r"\d+ \| ", line):  # the hint held a newline
            if not prev:
                continue
            line = prev + " " + line
        prev = ""
        p = [x.strip() for x in line.split(" | ")]
        li = next(i for i, x in enumerate(p) if x.startswith("Lambda:"))
        yield step, p[1], p[li - 1], float(p[li].split()[1])


def main(argv):
    from_step, show, specs = 2000, False, []
    it = iter(argv)
    for a in it:
        if a == "--from-step":
            from_step = int(next(it))
        elif a == "--show":
            show = True
        else:
            specs.append(a)
    res = collections.defaultdict(lambda: [0, 0, 0])  # (arm, bucket) -> [n, copies, <=15 words]
    for spec in specs:
        arm, files = spec.split("=", 1)
        for f in files.split(","):
            for step, hint, out, lam in records(f):
                ow = words(out)
                if step < from_step or not ow:
                    continue
                hw = set(words(hint))
                copy = sum(w in hw for w in ow) / len(ow) >= 0.5
                b = "lam<0.3" if lam < 0.3 else ("lam 0.3-0.6" if lam < 0.6 else "lam>=0.6")
                r = res[(arm, b)]
                r[0] += 1
                r[1] += copy
                r[2] += len(ow) <= 15
                if copy and show:
                    print("COPY", arm, lam, repr(hint), "=>", out[:110])
    for k in sorted(res):
        n, c, s = res[k]
        print(f"{k[0]:18s} {k[1]:12s} n={n:4d} copies={c:3d} ({c / n:5.1%}) <=15 words={s / n:5.1%}")


if __name__ == "__main__":
    main(sys.argv[1:])
