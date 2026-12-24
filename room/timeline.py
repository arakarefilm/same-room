"""SAME ROOM timeline: text, changes, edit, light. Picture, room script and sound read from here."""
import math, os

DURATION = 157.0
FIRST_CUT = 94.0                # first return to the first state
QUIET = (89.0, 93.9)       # full silence during "Eighteen."
CHANGES_END = 92.0

LANGUAGE = os.environ.get('FILM_LANGUAGE', 'en')      # language of the text: tr or en

CAPTIONS = [                    # (start, end, text)
    (3.0, 7.6, 'Bu odaya iyi bak.'),
    (9.0, 12.8, 'Kamera kımıldamayacak.'),
    (14.0, 17.8, 'Kesme olmayacak.'),
    (19.0, 23.6, 'Ama bir şeyler değişecek.'),
    (25.0, 30.2, 'Fark edersen içinden say.'),
    (35.0, 40.0, 'Büyüdüğün evi düşün.'),
    (43.0, 48.0, 'Duvarları ne renkti?'),
    (52.0, 57.4, 'Halısını hatırlıyor musun?'),
    (61.0, 66.4, 'Pencereden ne görünürdü?'),
    (71.0, 75.4, 'Eminsin, değil mi?'),
    (79.0, 83.0, 'Kaç şey değişti?'),
    (84.0, 85.4, 'Bir mi?'),
    (86.4, 88.7, 'Üç mü?'),
    (90.0, 93.4, 'On sekiz.'),
    (95.0, 98.6, 'İlk hâli buydu.'),
    (111.3, 115.0, 'Kedi vardı.'),
    (116.6, 120.0, 'Hiçbir şey gizlenmedi.'),
    (121.0, 124.6, 'Hepsi gözünün önünde oldu.'),
    (125.8, 128.7, 'Birini söylemedim.'),
    (137.4, 142.4, 'Benim saçım ne zaman ağardı?'),
]
CAPTIONS_SPECIAL = [               # (start, end, text, cap height in 1080p pixels, x center, baseline)
    (145.0, 150.0, 'Birbirinize iyi bakın.', 92, .5, .852),
    (147.1, 150.1, 'Annen', 92, .672, .950),
    (151.4, 155.9, 'Aynı Oda', 190, .5, .535),
    (152.5, 155.7, 'Görüntü, ses ve harfler kodla üretildi.', 46, .5, .655),
]

ENGLISH = {
    'Bu odaya iyi bak.': 'Take a good look at this room.',
    'Kamera kımıldamayacak.': "The camera won't move.",
    'Kesme olmayacak.': 'There will be no cuts.',
    'Ama bir şeyler değişecek.': 'But things will change.',
    'Fark edersen içinden say.': 'If you notice, keep count.',
    'Büyüdüğün evi düşün.': 'Think of the house you grew up in.',
    'Duvarları ne renkti?': 'What color were the walls?',
    'Halısını hatırlıyor musun?': 'Do you remember the rug?',
    'Pencereden ne görünürdü?': 'What could you see from the window?',
    'Eminsin, değil mi?': "You're sure, aren't you?",
    'Kaç şey değişti?': 'How many things changed?',
    'Bir mi?': 'One?',
    'Üç mü?': 'Three?',
    'On sekiz.': 'Eighteen.',
    'İlk hâli buydu.': 'This is how it was.',
    'Kedi vardı.': 'There was a cat.',
    'Hiçbir şey gizlenmedi.': 'Nothing was hidden.',
    'Hepsi gözünün önünde oldu.': 'It all happened right in front of you.',
    'Birini söylemedim.': "There's one I didn't mention.",
    'Benim saçım ne zaman ağardı?': 'When did my hair turn gray?',
    'Birbirinize iyi bakın.': 'Take care of each other.',
    'Annen': 'Mom',
    'Aynı Oda': 'Same Room',
    'Görüntü, ses ve harfler kodla üretildi.': 'Every picture, sound and letter is code.',
    'duvar': 'wall',
    'lambri': 'paneling',
    'parke': 'floor',
    'halının deseni': 'rug pattern',
    'pencere': 'window',
    'manzara': 'view',
    'perde': 'curtains',
    'halının biçimi': 'rug shape',
    'koltuk': 'armchair',
    'koltuğun rengi': 'its color',
    'çerçeveler': 'frames',
    'saat': 'clock',
    'lamba': 'lamp',
    'bitki': 'plant',
    'sehpa': 'table',
    'bardak': 'tea',
    'kitaplar': 'books',
}
if LANGUAGE == 'en': CAPTIONS, CAPTIONS_SPECIAL = [(a, b, ENGLISH[m]) for a, b, m in CAPTIONS], [(a, b, ENGLISH[m], *k) for a, b, m, *k in CAPTIONS_SPECIAL]

# Edit: (start, what). `'last'` and `'first'` are the two states of the room, `'k'` crops to the cat, `'photo'` to the photo on the console. The camera is always in the same place.
EDIT = [(0.0, 'take'), (94.0, 'first'), (99.0, 'last'), (101.0, 'first'), (103.0, 'last'), (104.0, 'first'), (105.0, 'last'), (105.5, 'first'),
         (106.0, 'last'), (106.5, 'first'), (107.0, 'last'), (107.5, 'first'), (108.0, 'k-first'), (111.0, 'k-last'), (113.0, 'k-first'), (114.0, 'k-last'),
         (115.6, 'last'), (129.0, 'photo'), (144.0, 'last')]
# Seventeen changes are circled in red pencil, speeding up with the edit; the circles stay until the edit ends. The eighteenth is the cat.
# (time, name, circle: center x, y, radius x, y; label: center x, baseline y) in 1920x1080 pixels. Whichever state is on screen, the circle sits on its object.
LABELS_END = 108.0
LABELS = [(99.0, 'duvar', (672, 78, 150, 52), (672, 92)), (99.5, 'lambri', (934, 540, 116, 62), (934, 554)), (100.0, 'parke', (232, 962, 172, 62), (232, 978)), (100.5, 'halının deseni', (1012, 880, 142, 74), (1300, 1010)),
          (101.0, 'pencere', (1320, 262, 236, 196), (968, 66)), (101.5, 'manzara', (1222, 268, 86, 80), (1400, 262)), (102.0, 'perde', (1556, 392, 86, 356), (1700, 148)), (102.5, 'halının biçimi', (1012, 896, 640, 146), (1130, 765)),
          (103.0, 'koltuk', (430, 700, 285, 246), (770, 480)), (103.25, 'koltuğun rengi', (455, 572, 150, 58), (322, 420)), (103.5, 'çerçeveler', (506, 214, 200, 118), (398, 84)), (103.75, 'saat', (840, 226, 92, 128), (985, 180)),
          (104.0, 'lamba', (206, 250, 112, 92), (132, 122)), (104.25, 'bitki', (1718, 520, 96, 182), (1764, 320)), (104.5, 'sehpa', (786, 816, 196, 190), (700, 1040)), (104.75, 'bardak', (792, 682, 64, 66), (988, 698)), (105.0, 'kitaplar', (1418, 536, 84, 66), (1440, 660))]
if LANGUAGE == 'en': LABELS = [(a, ENGLISH[m], *k) for a, m, *k in LABELS]
BIRDS = (32.6, 57.3, 119.0)  # bird shadow crossing the wall

# Photograph: first it stays as it is, then the room's 92 seconds pass in five and the hair grays before your eyes.
YEARS = (131.2, 136.4)
PHOTO_LAMP = 7.             # lamp far away: in the close crop it brightens like the eye adjusting to the dark
EVENING = (138.6, 143.4)      # daylight withdraws
LAMP_TIME = 142.5               # the lamp clicks on
LAMP_OFF = (148.8, 150.0, 151.2)   # the lamp goes off; the room stays in moonlight; fades out
TITLE_TIME = (151.4, 154.9)

CHANGES = {                 # name: (start, end) s. The ones that move large edges (armchair, rug, landscape) get the longest time
    'walls': (3, 80), 'window_frame': (8, 90), 'landscape': (2, 91), 'curtain': (14, 90), 'armchair': (3, 92), 'chair_color': (2, 78),
    'cat': (12, 92), 'rug': (5, 80), 'rug_shape': (4, 92), 'parquet': (1, 72), 'picture_frame': (6, 91), 'clock': (18, 91),
    'lamp': (5, 88), 'herb': (2, 92), 'side_table': (9, 88), 'glass_cup': (26, 88), 'book': (16, 88), 'wainscot': (22, 92),
    'mother': (4, 91),        # the nineteenth: the film does not mention it when counting
}

# The cat's small twitches: (screen x, y, radius) in the room framing and in the close crop; times in seconds
EAR, EAR_AT = ((.222, .545, .012), (.44, .42, .045)), (10.4, 21.9, 33.5, 109.6, 113.5)
TAIL, TAIL_AT = ((.250, .640, .016), (.50, .66, .055)), (6.2, 16.8, 27.0, 40.5, 110.2)


def k(label, t):
    """0..1 progress: soft at the ends, constant speed in the middle."""
    a, b = CHANGES[label]; u = min(max((t - a) / (b - a), 0.), 1.); e = .16
    v = u * u / (2 * e) if u < e else (1 - e - (1 - u) ** 2 / (2 * e) if u > 1 - e else u - e / 2)
    return v / (1 - e)


def everything(t):
    return {a: k(a, t) for a in CHANGES}


def years_at(t):
    """Age of the room in the photo shot, 0..1."""
    u = min(max((t - YEARS[0]) / (YEARS[1] - YEARS[0]), 0.), 1.); return u * u * (3 - 2 * u) * .55 + u * .45


def light_up(t):
    """(day 1..0, night goes down to -0.9; lamp 0..1)"""
    u = min(max((t - EVENING[0]) / (EVENING[1] - EVENING[0]), 0.), 1.); day = 1 - u; lam = 0. if t < LAMP_TIME else (1 - math.exp(-(t - LAMP_TIME) / .05)) * (1 + .012 * math.sin(t * 9.1) * math.sin(t * 5.3))
    if t > LAMP_OFF[0]: lam *= math.exp(-(t - LAMP_OFF[0]) / .06); day = -.9 * min(max((t - LAMP_OFF[1]) / (LAMP_OFF[2] - LAMP_OFF[1]), 0.), 1.)
    return day, lam


def twitch(t, moments, duration=.16, repeats=1.):
    """Twitch: starts suddenly, dies away."""
    v = 0.
    for a in moments:
        u = t - a
        if 0 <= u < 6 * duration: v += (1 - math.exp(-u / (duration * .15))) * math.exp(-u / duration) * math.cos(u / duration * 2.2 * repeats)
    return v
