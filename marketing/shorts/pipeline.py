"""AI Shorts prototype: script/topic -> Korean narrated 9:16 MP4 -> PRIVATE YouTube upload."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from datetime import datetime

import requests
from PIL import Image, ImageDraw, ImageFont

BASE = Path(__file__).resolve().parent
OUT = BASE / "output"


def env():
    p = BASE / ".env"
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.strip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"'))


def cmd(argv):
    result = subprocess.run(argv, text=True, capture_output=True, encoding="utf-8", errors="replace")
    if result.returncode:
        raise RuntimeError(result.stderr[-1800:])
    return result.stdout.strip()


def valid(data):
    if not isinstance(data, dict):
        raise ValueError("대본은 JSON 객체여야 합니다.")
    scenes = data.get("scenes", [])
    if not 3 <= len(scenes) <= 8:
        raise ValueError("장면은 3~8개 입력하세요.")
    for scene in scenes:
        if not isinstance(scene, dict) or not scene.get("headline") or not scene.get("narration"):
            raise ValueError("모든 장면에는 headline, narration 값이 필요합니다.")
    return data


def script_from_gemini(topic):
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("AI 생성은 GEMINI_API_KEY가 필요합니다. 키가 없다면 --script 옵션을 사용하세요.")
    model = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
    prompt = (
        f"주제: {topic}\n"
        "대학생용 25~40초 한국어 숏폼 대본을 순수 JSON으로 작성. "
        "형식: {\"title\":\"...\",\"description\":\"...\",\"scenes\":["
        "{\"headline\":\"...\",\"narration\":\"...\"}]}. "
        "5장면. 헤드라인 25자 이하, 내레이션 35~65자. "
        "검증 안 된 숫자와 거짓 서비스 경험을 쓰지 마세요. "
        "읽는 사람에게 실제 도움을 주는 구체적인 내용만 작성."
    )
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    res = requests.post(url, params={"key": key}, json={
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"responseMimeType": "application/json"}
    }, timeout=90)
    res.raise_for_status()
    data = res.json()["candidates"][0]["content"]["parts"][0]["text"]
    return valid(json.loads(data))


def korean_font(size):
    places = [
        os.environ.get("KOREAN_FONT_PATH", ""),
        "C:/Windows/Fonts/malgunbd.ttf",
        "/usr/share/fonts/truetype/nanum/NanumSquareB.ttf"
    ]
    for location in places:
        if location and Path(location).exists():
            return ImageFont.truetype(location, size)
    raise RuntimeError("한글 폰트를 찾지 못했습니다. .env에 KOREAN_FONT_PATH를 설정하세요.")


def wrap(txt, drawer, ff, max_width):
    rows = []
    line = ""
    for ch in txt:
        if ch == "\n":
            rows.append(line)
            line = ""
            continue
        trial = line + ch
        if line and drawer.textbbox((0, 0), trial, font=ff)[2] > max_width:
            rows.append(line)
            line = ch
        else:
            line = trial
    if line:
        rows.append(line)
    return rows


def slide(scene, i, count, path, w=720, h=1280):
    img = Image.new("RGB", (w, h), "#0e1628")
    d = ImageDraw.Draw(img)
    for y in range(h):
        t = y / h
        d.line((0, y, w, y), fill=(12+int(t*8), 22+int(t*12), 40+int(t*16)))
    pad = round(w * .075)
    label = korean_font(round(w*.04))
    title = korean_font(round(w*.077))
    body = korean_font(round(w*.045))
    d.rounded_rectangle((pad, round(h*.1), w-pad, round(h*.15)), radius=15, fill="#12665b")
    d.text((pad+20, round(h*.11)), "AI STUDY | QUICK TIP", fill="#edfff7", font=label)
    d.text((pad, round(h*.235)), f"{i:02d} / {count:02d}", fill="#76ebcb", font=label)
    for j, row in enumerate(wrap(scene["headline"], d, title, w-2*pad)[:4]):
        d.text((pad, round(h*.30)+j*round(w*.098)), row, fill="white", font=title)
    d.rounded_rectangle((pad-10, round(h*.67), w-pad+10, round(h*.91)), radius=22, fill="#1f2d45")
    for j, row in enumerate(wrap(scene["narration"], d, body, w-2*pad-35)[:6]):
        d.text((pad+12, round(h*.705)+j*round(w*.058)), row, fill="#dce9f2", font=body)
    d.rectangle((0,h-12,w,h),fill="#334052")
    d.rectangle((0,h-12,round(w*i/count),h),fill="#69e4be")
    img.save(path)


async def speech(text, output):
    try:
        import edge_tts
    except ImportError:
        raise RuntimeError("edge-tts가 설치되지 않았습니다. requirements.txt를 설치하세요.")
    voice = os.environ.get("TTS_VOICE", "ko-KR-SunHiNeural")
    await edge_tts.Communicate(text, voice).save(str(output))


def create_mp4(data, directory, silent=False):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise RuntimeError("FFmpeg/ffprobe가 없습니다. winget install Gyan.FFmpeg")
    directory.mkdir(parents=True)
    scenes = data["scenes"]
    audio = directory / "voice.mp3"
    texts = [str(s["narration"]) for s in scenes]
    if not silent:
        asyncio.run(speech(". ".join(texts), audio))
        total = float(cmd(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                           "-of", "default=noprint_wrappers=1:nokey=1", str(audio)])) + 1
    else:
        total = len(scenes) * 3.8
    weights = [max(len(x), 12) for x in texts]
    lengths = [max(2, total*x/sum(weights)) for x in weights]
    concat = []
    for i, scene in enumerate(scenes, 1):
        name = f"slide_{i:02d}.png"
        slide(scene, i, len(scenes), directory / name)
        concat.append(f"file '{name}'\nduration {lengths[i-1]:.3f}")
    concat.append(f"file 'slide_{len(scenes):02d}.png'")
    (directory / "slides.txt").write_text("\n".join(concat)+"\n", encoding="utf-8")
    (directory / "script.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    destination = directory / "short.mp4"
    args = ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
            "-i", str(directory / "slides.txt")]
    if silent:
        args += ["-f","lavfi","-i","anullsrc=channel_layout=stereo:sample_rate=44100"]
    else:
        args += ["-i", str(audio)]
    args += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "27",
             "-pix_fmt", "yuv420p", "-r", "24", "-c:a", "aac", "-b:a", "128k",
             "-t", str(round(sum(lengths), 3)), "-movflags", "+faststart", str(destination)]
    cmd(args)
    return destination


def upload_private(file, data):
    try:
        from google.oauth2.credentials import Credentials
        from google_auth_oauthlib.flow import InstalledAppFlow
        from google.auth.transport.requests import Request
        from googleapiclient.discovery import build
        from googleapiclient.http import MediaFileUpload
    except ImportError:
        raise RuntimeError("Google API 패키지를 requirements.txt로 설치하세요.")
    secret = BASE / "client_secret.json"
    token = BASE / "token.json"
    if not secret.exists():
        raise RuntimeError("Google Cloud 데스크톱 OAuth의 client_secret.json이 필요합니다.")
    scope = ["https://www.googleapis.com/auth/youtube.upload"]
    creds = Credentials.from_authorized_user_file(str(token), scope) if token.exists() else None
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            creds = InstalledAppFlow.from_client_secrets_file(str(secret), scope).run_local_server(port=0)
        token.write_text(creds.to_json(), encoding="utf-8")
    api = build("youtube", "v3", credentials=creds)
    req = api.videos().insert(part="snippet,status", body={
        "snippet": {"title": str(data.get("title", "AI 공부 팁"))[:100],
                    "description": str(data.get("description", ""))[:4000],
                    "categoryId": "27"},
        "status": {"privacyStatus": "private", "selfDeclaredMadeForKids": False}},
        media_body=MediaFileUpload(str(file), mimetype="video/mp4", resumable=True))
    result = None
    while result is None:
        _, result = req.next_chunk()
    return result["id"]


def main():
    env()
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--topic")
    group.add_argument("--script", type=Path)
    parser.add_argument("--silent", action="store_true", help="오프라인 무음 테스트")
    parser.add_argument("--upload", action="store_true", help="유튜브 비공개 업로드")
    options = parser.parse_args()
    data = (valid(json.loads(options.script.read_text(encoding="utf-8-sig")))
            if options.script else script_from_gemini(options.topic))
    title = re.sub(r"[^a-zA-Z0-9가-힣_-]+", "-", str(data.get("title", "short")))[:32]
    folder = OUT / (datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + title)
    video = create_mp4(data, folder, silent=options.silent)
    print("MP4 생성 완료:", video)
    if options.upload:
        id_ = upload_private(video, data)
        print("유튜브 비공개 업로드 완료:", f"https://www.youtube.com/watch?v={id_}")
    else:
        print("업로드는 실행하지 않았습니다. 영상 검토 후 --upload 옵션을 사용하세요.")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError, requests.RequestException) as err:
        print("오류:", err, file=sys.stderr)
        sys.exit(1)
