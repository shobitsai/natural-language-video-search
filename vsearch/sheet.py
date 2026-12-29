"""Draw a contact sheet: the chosen frame for each query with its ID, time and score."""
import json
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .index import load_queries
from .video import list_videos, read_frame

WIDTH, HEIGHT, CAPTION, COLUMNS = 640, 360, 84, 2


def draw(videos_dir, queries_path, answers_path, out_path):
    videos = list_videos(videos_dir)
    texts = {q["id"]: q["text"] for q in load_queries(queries_path)}
    answers = json.loads(Path(answers_path).read_text(encoding="utf-8"))
    rows = max(1, -(-len(answers) // COLUMNS))
    sheet = Image.new("RGB", (WIDTH * COLUMNS, (HEIGHT + CAPTION) * rows), "white")
    pen = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=17)
    for i, answer in enumerate(answers):
        x, y = (i % COLUMNS) * WIDTH, (i // COLUMNS) * (HEIGHT + CAPTION)
        if answer["status"] == "FOUND":
            frame = read_frame(videos[answer["video_id"]], answer["time_s"])
            sheet.paste(Image.fromarray(frame).resize((WIDTH, HEIGHT)), (x, y))
            title = f"{answer['id']}  {answer['video_id']} @ {answer['time_s']:.2f}s  score {answer['score']:.3f}"
        else:
            pen.rectangle((x, y, x + WIDTH - 1, y + HEIGHT - 1), fill="lightgrey")
            pen.text((x + WIDTH // 2, y + HEIGHT // 2), "NOT_FOUND", fill="black", font=font, anchor="mm")
            title = f"{answer['id']}  NOT_FOUND"
        body = textwrap.wrap(texts.get(answer["id"], ""), 72)[:2]
        pen.text((x + 10, y + HEIGHT + 6), "\n".join([title, *body]), fill="black", font=font)
    sheet.save(out_path, quality=88)
