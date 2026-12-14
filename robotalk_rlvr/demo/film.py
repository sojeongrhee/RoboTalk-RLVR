"""Compose the video of a captured episode: above the fixed outside camera, below one caption row for each robot.

A call that acts on the scene is shown as: the picture before it with its target marked, then the picture after it with the verdict.
Pictures change by a hard cut; no motion is made up. Messages are the agents' own words."""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .capture import H, W

HEIGHT, FPS = 1080, 30
BACK, TEXT, DIM, OFF, GOOD, BAD, LINE = "#142126", "#f3f5f6", "#b9c6ce", "#6d7f88", "#6fdc9c", "#ff6b6b", "#42565f"
COLOR = dict(Panda="#5aa9ff", GR1="#c58bff", UR5e="#ff9a3c")
END = dict(goal_satisfied="goal reached", mutual_wait_deadlock="deadlock: both robots wait", budget_exhausted="no calls left")
SILENT = ("communicate", "get_image", "wait_for_signal")


class Pen:
    def __init__(self, font=None):
        self.file, self.fonts = font, {}

    def font(self, size):
        if size not in self.fonts:
            self.fonts[size] = ImageFont.truetype(str(self.file), size) if self.file else ImageFont.load_default(size)
        return self.fonts[size]

    def lines(self, text, size, width):
        f, out = self.font(size), []
        for part in str(text).split("\n"):
            line = ""
            for word in part.split():
                longer = f"{line} {word}".strip()
                if f.getlength(longer) <= width or not line:
                    line = longer
                else:
                    out.append(line)
                    line = word
            out.append(line)
        return out

    def write(self, draw, x, y, text, size, color=TEXT, width=W, rows=99):
        lines = self.lines(text, size, width)
        if len(lines) > rows:
            lines = lines[:rows]
            lines[-1] += " ..."
        for line in lines:
            draw.text((x, y), line, font=self.font(size), fill=color)
            y += round(size * 1.3)
        return y


def words(call):
    """One line that says what a call does."""
    a, tool = call["args"], str(call["tool"])
    if tool == "communicate":
        return f'"{a.get("message", "")}"'
    if tool == "get_image":
        return "looks: " + ", ".join(map(str, a.get("views") or []))
    if tool == "wait_for_signal":
        return f"waits for {a.get('from', '?')}: {a.get('about', '')}"
    return f"{tool.replace('_', ' ')}: " + ", ".join(f"{v}" for v in a.values() if isinstance(v, (str, int, float)))


def goal_text(c):
    if c.get("kind") == "machine_flag_true":
        return " ".join(map(str, c.get("machine_path") or [])).replace("_", " ")
    what = c.get("object_id") or f"{c.get('count', '')} of {', '.join(c.get('object_ids') or [])}"
    where = c.get("location") or " or ".join(map(str, c.get("locations") or []))
    return f"{what} at {where}" if where else json.dumps(c)


class Film:
    def __init__(self, clip, folder: Path, pen: Pen):
        self.clip, self.folder, self.pen, self.beats = clip, folder, pen, []
        m = clip["manifest"]
        same = len(set(m["team"])) == 1
        self.label = [f"{name} {i}" if same else name for i, name in enumerate(m["team"])]
        self.color = [COLOR[name] for name in m["team"]] if not same else [COLOR[m["team"][0]], "#ffd166"]
        self.role = ["coordinator" if f"agent_{i}" == m["coordinator"] else "follower" for i in range(2)]

    def picture(self, n, goals, marks=()):
        im = Image.open(self.folder / f"s{n:03d}.png").convert("RGB")
        d, pen = ImageDraw.Draw(im), self.pen
        for at, color, cross in marks:
            x, y = at
            d.ellipse((x - 27, y - 27, x + 27, y + 27), outline=BACK, width=10)
            d.ellipse((x - 25, y - 25, x + 25, y + 25), outline=color, width=6)
            if cross:
                d.line((x - 16, y - 16, x + 16, y + 16), fill=color, width=7)
                d.line((x - 16, y + 16, x + 16, y - 16), fill=color, width=7)
        for i, (x, y) in enumerate(self.clip["states"][n]["robots"]):
            w = pen.font(26).getlength(self.label[i]) + 26
            x, y = min(max(x, w / 2 + 8), W - w / 2 - 8), min(max(y - 36, 30), H - 60)
            d.rounded_rectangle((x - w / 2, y - 20, x + w / 2, y + 20), 8, fill=self.color[i], outline=BACK, width=2)
            d.text((x, y), self.label[i], font=pen.font(26), fill="#101a1e", anchor="mm")
        rows = [(goal_text(c), bool(g)) for c, g in zip(self.clip["goal_conditions"], goals)]
        if rows:
            width = min(900, max(pen.font(22).getlength(t) for t, _ in rows) + 70)
            box = Image.new("RGB", (round(width), 34 * len(rows) + 50), BACK)
            b = ImageDraw.Draw(box)
            b.text((14, 8), "Goal", font=pen.font(24), fill=TEXT)
            for k, (text, met) in enumerate(rows):
                y = 44 + 34 * k
                b.ellipse((16, y + 4, 34, y + 22), outline=GOOD if met else DIM, fill=GOOD if met else None, width=3)
                b.text((46, y), text, font=pen.font(22), fill=GOOD if met else DIM)
            im.paste(Image.blend(im.crop((W - box.width - 16, 16, W - 16, 16 + box.height)), box, 0.82), (W - box.width - 16, 16))
        return im

    def frame(self, step, n, goals, rows, marks=()):
        """rows: for each robot (text, verdict or None, bright)."""
        im = Image.new("RGB", (W, HEIGHT), BACK)
        im.paste(self.picture(n, goals, marks), (0, 0))
        d, pen = ImageDraw.Draw(im), self.pen
        d.text((24, 812), "step", font=pen.font(22), fill=DIM)
        d.text((24, 838), f"{step}", font=pen.font(48), fill=TEXT)
        d.text((24, 900), f"of {len(self.clip['cycles'])}", font=pen.font(22), fill=DIM)
        for i, (text, verdict, bright) in enumerate(rows):
            y = 808 + 136 * i
            if i:
                d.line((140, y - 6, W - 24, y - 6), fill=LINE, width=2)
            d.text((140, y + 8), self.label[i], font=pen.font(34), fill=self.color[i])
            d.text((140, y + 54), self.role[i], font=pen.font(22), fill=DIM)
            end = pen.write(d, 360, y + 8, text, 27, TEXT if bright else OFF, width=W - 400, rows=3 if verdict is None else 2)
            if verdict:
                ok, why = verdict
                pen.write(d, 360, end + 2, "accepted" if ok else f"refused: {why}", 25, GOOD if ok else BAD, width=W - 400, rows=1)
        return im

    def card(self, title, rows):
        im = Image.new("RGB", (W, HEIGHT), BACK)
        d = ImageDraw.Draw(im)
        y = self.pen.write(d, 120, 110, title, 58) + 20
        d.line((120, y, W - 120, y), fill=LINE, width=3)
        y += 40
        for name, text in rows:
            d.text((120, y), name, font=self.pen.font(32), fill=DIM)
            y = self.pen.write(d, 480, y, text, 32, width=W - 600) + 22
        return im

    def compose(self):
        c, m = self.clip, self.clip["manifest"]
        mode = "L0: no reach check" if m["level"] == "L0" else "L1-v5: every pick and place needs a reachable arm configuration"
        goal = "\n".join(goal_text(g) for g in c["goal_conditions"]) or "see RoboTalk's task definition"
        rows = [("Robots", " + ".join(f"{a} ({r})" for a, r in zip(self.label, self.role))), ("Simulation", mode), ("Goal", goal)]
        self.beats.append((self.card(m["task"].replace("_", " "), rows), 4.0))
        said, k = [("", None, False)] * 2, 0
        cycles = c["cycles"]
        while k < len(cycles):
            last = k
            looks = lambda x: all(q["tool"] == "get_image" and q["accepted"] for q in x["calls"])  # noqa: E731
            while looks(cycles[k]) and last + 1 < len(cycles) and looks(cycles[last + 1]):
                last += 1
            cycle, goals = cycles[last], c["goals"][k]
            step = f"{k + 1}" if last == k else f"{k + 1}-{last + 1}"
            rows = [(t, v, False) for t, v, _ in said]
            acts, length = [], 0
            for q in cycle["calls"]:
                i = int(q["agent"][-1])
                rows[i] = (words(q), None if q["accepted"] else (False, q["why"]), True)
                if q["tool"] == "communicate":
                    length += len(rows[i][0])
                if q["tool"] not in SILENT:
                    acts.append((i, q))
            if not acts:
                self.beats.append((self.frame(step, cycle["after"], c["goals"][last + 1], rows), max(1.2, min(8.0, 1.5 + length / 24)) if length else 1.2))
            else:
                target = lambda n, q: c["states"][n]["objects"].get(q["args"].get("object_id"))  # noqa: E731
                before = [(rows[i][0], None, True) if i in dict(acts) else rows[i] for i in range(2)]
                marks = [(target(cycle["before"], q), self.color[i], False) for i, q in acts if target(cycle["before"], q)]
                self.beats.append((self.frame(step, cycle["before"], goals, before, marks), 1.8))
                for i, q in acts:
                    rows[i] = (rows[i][0], (q["accepted"], q["why"]), True)
                marks = [(target(cycle["after"], q), self.color[i] if q["accepted"] else BAD, not q["accepted"]) for i, q in acts
                         if target(cycle["after"], q)]
                refused = any(not q["accepted"] for _, q in acts)
                self.beats.append((self.frame(step, cycle["after"], c["goals"][last + 1], rows, marks), 3.0 if refused else 2.0))
            said, k = rows, last + 1
        r = m["replayed"]
        rows = [("Goal", "reached" if r["goal"] else "not reached"), ("Refused calls", str(r["rejections"])),
                ("Strict success", "yes" if r["strict"] else "no"), ("End", END.get(r["termination"], r["termination"].replace("_", " "))),
                ("Video", "recorded calls replayed in the simulator; the verdicts equal the recorded ones")]
        self.beats.append((self.card("Result", rows), 4.0))
        return self

    def save(self, path: Path) -> float:
        import av
        total = 0
        with av.open(str(path), "w", format="mp4", options={"movflags": "+faststart"}) as out:
            stream = out.add_stream("libx264", rate=FPS)
            stream.width, stream.height, stream.pix_fmt = W, HEIGHT, "yuv420p"
            stream.options = {"preset": "veryfast", "crf": "20", "g": "30"}
            for image, seconds in self.beats:
                array = av.VideoFrame.from_image(image).reformat(format="yuv420p").to_ndarray()
                for _ in range(round(seconds * FPS)):
                    frame = av.VideoFrame.from_ndarray(array, format="yuv420p")
                    frame.pts = total
                    out.mux(stream.encode(frame))
                    total += 1
            out.mux(stream.encode())
        with av.open(str(path)) as f:
            if sum(1 for _ in f.decode(video=0)) != total:
                raise RuntimeError(f"{path} is not complete")
        return round(total / FPS, 2)
