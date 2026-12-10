#!/usr/bin/env python3
"""Tanidigi ve tanimadigi tum nesneleri kutulayan, tanimadiklarini Claude'a sorup ogrenen uygulama.

Kullanim (repo klasorunden):
    python3 explore.py               # onizleme penceresiyle (masaustu ya da VNC)
    python3 explore.py --headless    # pencere yok, olaylar terminale yazilir (SSH)
    python3 explore.py --config config.toml --model claude-opus-5-5
"""

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def parse_args():
    p = argparse.ArgumentParser(description="Bilinmeyen nesneleri bul ve ogren")
    p.add_argument("--config", default="config.toml", help="Ayar dosyasi (yoksa varsayilanlar)")
    p.add_argument("--headless", action="store_true", help="Onizleme acma, olaylari terminale yaz")
    p.add_argument("--model", help="Claude modeli (ayar dosyasindaki oracle.model degerini ezer)")
    return p.parse_args()


def main():
    args = parse_args()
    os.chdir(ROOT)  # data/, models/, assets/ yollari repo kokune gore
    sys.path.insert(0, str(ROOT))

    from rpicam.config import load_config

    cfg = load_config(Path(args.config))
    if args.model:
        cfg.oracle.model = args.model

    if not cfg.camera.embedder_path.exists():
        sys.exit(f"{cfg.camera.embedder_path} yok. Once calistirin: python3 tools/prepare_embedder.py")
    try:
        from rpicam.oracle import ClaudeIdentifier, OracleWorker
        identifier = ClaudeIdentifier(cfg.oracle)
    except ImportError:
        sys.exit("'anthropic' paketi yok. Kurun: pip install -r requirements-pi.txt")

    from rpicam.camera import ImxCamera
    from rpicam.embedder import Embedder
    from rpicam.memory import Memory
    from rpicam.pipeline import Pipeline

    embedder = Embedder(cfg.camera.embedder_path)
    memory = Memory(cfg.memory)
    worker = OracleWorker(identifier.identify, cfg.oracle, cfg.oracle.counter_path)
    camera = ImxCamera(cfg.camera)
    pipeline = Pipeline(cfg, embedder.embed, memory, worker)

    print(f"Claude modeli: {cfg.oracle.model}, gunluk soru siniri: {cfg.oracle.daily_limit}")
    print("Model kameraya yukleniyor (ilk calistirmada biraz surebilir)...")
    worker.start()
    camera.start(show_preview=not args.headless)
    print("Calisiyor. Cikmak icin Ctrl+C.")

    frames, last_summary = 0, time.monotonic()
    try:
        while True:
            frame, coco = camera.capture()
            shown, events = pipeline.process(frame, coco)
            camera.set_overlay(shown)
            frames += 1
            for e in events:
                print(f"[{time.strftime('%H:%M:%S')}] {e}", flush=True)
            now = time.monotonic()
            if args.headless and now - last_summary >= 1.0:
                fps = frames / (now - last_summary)
                summary = ", ".join(f"{s.text}" for s in shown) or "-"
                print(f"[{time.strftime('%H:%M:%S')}] {fps:4.1f} kare/sn | {len(shown)} nesne: {summary}", flush=True)
                frames, last_summary = 0, now
    except KeyboardInterrupt:
        pass
    finally:
        worker.stop()
        camera.stop()
        memory.close()


if __name__ == "__main__":
    main()
