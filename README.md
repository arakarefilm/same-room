<img src="cover.jpg" width="100%" alt="The same living room twice: as it was when the film began on the left, as it is ninety seconds later on the right.">

# Same Room

Take a good look at this room. The camera won't move. There will be no cuts. But things will change.

Eighteen of them, right in front of you. You will catch a few. There is one more that the film doesn't mention until the end, and it is the reason I made it.

2 minutes 37 seconds, with sound. Every picture, sound and letter in it is code: no footage, no ready-made models, no samples, no fonts, no generated images.

## Watch it

**Now, in your browser:** [arakarefilm.github.io/same-room](https://arakarefilm.github.io/same-room/)

**Or keep it:** open [`index.html`](index.html) above, press the download button in the corner of the file, and double-click what you saved. It is one file of about 39 MB. Nothing to install, no internet needed.

There is no video inside. The light of this room takes a graphics card hours to compute, so the file carries the result: 93 moments, made by the scripts in `room/`. Your browser blends them and draws everything that moves on top, live.

Use a current desktop browser with WebGL 2; I tested it in Chrome and Firefox. On a slow machine the picture gets softer by itself instead of stuttering.

| Key | |
|---|---|
| Space or click | pause, continue |
| ← → | five seconds back or forward |
| F | full screen |
| L | English or Turkish |
| M | sound on or off |

## The thought behind it

We are bad at seeing slow change, even when someone tells us to look for it. In one experiment a color changed over twelve seconds, and only 31% of the people who were searching for the change found it. The studies, and what they do not prove, are in [SOURCES.md](SOURCES.md).

A room is a harmless place to learn that. A face is not.

## How it is made

All of the code was written by an AI, Claude Opus 5.6, in about 12 hours of work.

| Folder | |
|---|---|
| `room/` | The film. Blender scripts that build every object out of numbers (the cat is grown hair by hair, the blanket stitch by stitch) and compute the light of the room at 93 moments. `timeline.py` holds every sentence, change and cut. |
| `lib/` | The tools: a renderer, a sound engine, a singing voice, a typeface and the handwriting. |
| `web/` | The player inside `index.html`, and `build.py`, which packs everything into that one file. |

What your browser computes while you watch, frame by frame: the shadows of the leaves, the shafts of light, the dust, the steam, the cat's breath, the sea, the evening and the pencil. The piano is a physical model of strings, hammers and a soundboard. The humming at the end is air moving through a model of a throat.

## Draw it yourself

You need Python 3.12 or newer, [Blender](https://www.blender.org) 5.1, ffmpeg and a graphics card.

```
pip install -r requirements.txt
python bake.py --blender "path/to/blender"
```

It takes hours. To see it work first, add `--draft`: a small, grainy version in about ten minutes.

## Make your own

The request this film grew from is short. It is in [PROMPT.md](PROMPT.md), in Turkish and in English, written so that you can use it.

MIT license. Made by [Arakare](https://github.com/arakarefilm).
