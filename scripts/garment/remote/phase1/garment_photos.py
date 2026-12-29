"""The six fixed photos with their SAM 2 prompts. Coordinates are pixels of the 1728x2304 originals divided by 2.304."""
S = 2.304
SHIRT_LABEL = (355, 262, 385, 283)  # beige neck label: garment, although it has the colour of the floor

PHOTOS = {
    "blazer_front": dict(
        file="garment_top_blazer.png", garment="blazer", side="front", slot="outer", fabric="wool_blazer", box=(72, 208, 678, 900),
        pos=[(300, 600), (470, 600), (130, 780), (630, 780), (345, 420), (400, 285), (340, 290)],
        neg=[(376, 205), (335, 225), (418, 225), (376, 312), (345, 312), (405, 312), (373, 100), (376, 150)], hanger=True,
        inner=dict(box=(316, 240, 436, 545), pos=[(345, 400), (365, 280), (400, 345), (378, 440)], neg=[(300, 330), (455, 330), (330, 480), (430, 480), (376, 312)])),
    "blazer_back": dict(
        file="garment_top_blazer_back.png", garment="blazer", side="back", slot="outer", fabric="wool_blazer", box=(72, 212, 678, 890),
        pos=[(300, 500), (450, 500), (120, 780), (630, 780), (375, 236), (300, 240)],
        neg=[(376, 200), (345, 208), (408, 208), (373, 100), (376, 150)], hanger=True),
    "skirt_front": dict(
        file="garment_bottom_skirt.png", garment="skirt", side="front", slot="skirt", fabric="tweed_skirt", box=(150, 160, 602, 852),
        pos=[(375, 188), (375, 400), (375, 700), (190, 810), (570, 810)], neg=[(80, 500), (680, 500), (375, 100), (375, 900)]),
    "skirt_back": dict(
        file="garment_bottom_skirt_back.png", garment="skirt", side="back", slot="skirt", fabric="tweed_skirt", box=(150, 160, 602, 852),
        pos=[(320, 188), (375, 400), (300, 700), (190, 810), (570, 810)], neg=[(80, 500), (680, 500), (375, 100), (375, 900)]),
    "shirt_front": dict(
        file="garment_wrinkled_photo.png", garment="shirt", side="front", slot="top", fabric="cotton_shirt", box=(15, 218, 745, 815),
        pos=[(280, 500), (470, 600), (80, 690), (690, 700), (375, 243), (400, 797), (140, 520), (620, 520)],
        neg=[(300, 900), (100, 350), (680, 350), (150, 800), (660, 800)], protect=SHIRT_LABEL,
        inner=dict(box=(320, 224, 430, 290), pos=[(375, 245), (375, 270), (350, 250)], neg=[(335, 285), (412, 285), (375, 320)])),
    "shirt_back": dict(
        file="garment_wrinkled_photo_back.png", garment="shirt", side="back", slot="top", fabric="cotton_shirt", box=(12, 215, 745, 815),
        pos=[(280, 500), (470, 600), (70, 700), (700, 700), (375, 236), (140, 520), (620, 520)],
        neg=[(300, 900), (100, 350), (680, 350), (150, 800), (660, 800)]),
}
