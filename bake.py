"""Draws the whole film from nothing and packs it into index.html.

    python bake.py --blender "path/to/blender"            hours on one graphics card; stop it any time, it continues where it was
    python bake.py --blender "path/to/blender" --draft    a small, grainy version in about ten minutes
    add --video to get an mp4 in each language as well
"""
import argparse, os, subprocess, sys

ROOT = os.path.dirname(os.path.abspath(__file__)); ROOM = os.path.join(ROOT, 'room')


def run(*command, **env):
    print('>', *command, flush=True); subprocess.run([str(c) for c in command], cwd=ROOM, check=True, env={**os.environ, 'PYTHONUTF8': '1', **env})


def main():
    a = argparse.ArgumentParser(); a.add_argument('--blender', default='blender'); a.add_argument('--draft', action='store_true'); a.add_argument('--video', action='store_true'); a = a.parse_args()
    width, samples, frames = (960, 40, 'frame/draft') if a.draft else (1920, 128, 'frame/full'); os.makedirs(os.path.join(ROOM, 'data'), exist_ok=True)
    blender = lambda script, *more: run(a.blender, '-b', '--python-exit-code', 1, '-P', script, '--', *more); room = lambda *more: blender('room.py', '--width', width, '--samples', samples, '--out', frames, *more); python = lambda *more, **env: run(sys.executable, *more, **env)

    # the calendar, the radio dial and the photograph on the console are pictures inside the picture
    python('prints.py')
    if not os.path.exists(os.path.join(ROOM, 'data', 'mother.npy')): blender('portrait.py', '--sequence', 9, '--extent', 500 if a.draft else 1400, '--samples', 32 if a.draft else 192)

    # the light of the room, moment by moment
    room('--t', 0, '--passes', 'day', 'sun', 'near', 'photo', 'cat', 'catsun', 'catnear'); room('--t', 92, '--passes', 'day', 'sun', 'near', 'photo', 'cat', 'catsun', 'catnear', 'lamp', 'night', 'photolamp')
    if a.draft: room('--t', 23, 46, 69, '--passes', 'day', 'sun', 'near', 'photo')
    else: room('--start', 0, '--last', 92, '--stride', 2, '--passes', 'day', 'sun', 'near', 'photo'); room('--start', 1, '--last', 91, '--stride', 2, '--passes', 'day', 'sun')

    # the sound, then the page
    for language in ('en', 'tr'): python('soundtrack.py', '--out', os.path.join(ROOM, f'sound-{language}.wav'), FILM_LANGUAGE=language)
    sounds = [x for k in ('en', 'tr') for x in ('--sound', f'{k}={os.path.join(ROOM, f"sound-{k}.wav")}')]
    python(os.path.join(ROOT, 'web', 'build.py'), '--frames', os.path.join(ROOM, frames), *sounds, '--out', os.path.join(ROOT, 'draft.html' if a.draft else 'index.html'))
    for language in ('en', 'tr') if a.video else (): python('film.py', 'video', '--width', width, '--fps', 60, '--sound', os.path.join(ROOM, f'sound-{language}.wav'), '--out', os.path.join(ROOT, f'same-room-{language}.mp4'), FILM_LANGUAGE=language, FRAMES=os.path.join(ROOM, frames))


if __name__ == '__main__': main()
