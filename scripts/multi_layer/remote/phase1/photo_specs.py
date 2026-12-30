"""What is known about the four studio photos before any processing. Points are photo pixels, read by eye at 1/1.04 zoom (+-5 px).

SAM 2.1 prompts, button discs (their dark colour is not shading and must survive de-lighting) and construction landmarks.
"""
K = 1728 / 1659                                      # the photos were read at 1659 px width
P = lambda *q: [(round(x * K, 1), round(y * K, 1)) for x, y in q]
STAR_A, STAR_B = P((1551, 2104))[0], P((1427, 1981))[0]          # watermark stars, about 50 px radius

PHOTOS = {
    "bottom_front": {
        "pos": P((700, 1400), (1000, 1400), (830, 500), (640, 280), (1040, 280), (840, 250), (600, 1900), (1050, 1900)), "neg": P((830, 1500), (300, 1200), (1400, 1200), (829, 150)),
        "marks": [STAR_A],
        "buttons": [(*P((851, 309))[0], 19)],
        "regions": {"waist_interior": {"pos": P((845, 250), (720, 251), (960, 251)), "neg": P((750, 300), (950, 300), (620, 290), (1050, 290), (850, 309))}},
        "landmarks": {"fly_front_edge_top": P((829, 345)), "fly_stitch_end": P((829, 620)), "belt_loops": P((681, 311), (983, 311)),
                      "pleat_tops_viewer_left": P((625, 335), (664, 350)), "pleat_tops_viewer_right": P((994, 352), (1036, 335)), "side_pocket_ends_viewer_left": P((575, 325), (548, 470)),
                      "side_pocket_ends_viewer_right": P((1082, 325), (1110, 470)), "waistband_lower_edge_centre": P((829, 346)), "waistband_upper_edge_centre": P((829, 272))},
    },
    "bottom_back": {
        "pos": P((700, 1400), (1000, 1400), (740, 600), (700, 275), (950, 275), (600, 1900), (1050, 1900)), "neg": P((830, 1500), (300, 1200), (1400, 1200), (829, 150)),
        "marks": [STAR_A, STAR_B],
        "buttons": [(*P((634, 477))[0], 15), (*P((1023, 476))[0], 15)],
        "regions": {},
        "landmarks": {"welt_pocket_viewer_left_ends": P((570, 450), (736, 450)), "welt_pocket_viewer_right_ends": P((921, 448), (1086, 448)), "belt_loops": P((592, 290), (829, 280), (1066, 290)),
                      "centre_back_seam_ends": P((829, 330), (829, 795)), "waistband_lower_edge_centre": P((829, 308)), "crease_viewer_left": P((655, 1000), (635, 1985)), "crease_viewer_right": P((985, 1000), (1030, 1985))},
    },
    "jacket_front": {
        "pos": P((560, 1000), (1150, 1250), (300, 1200), (1350, 1200), (830, 600), (830, 340), (840, 1750), (220, 1650), (1440, 1650)), "neg": P((390, 1500), (1280, 1500), (100, 1000), (1560, 1000), (829, 200), (829, 1950)),
        "marks": [STAR_A],
        "buttons": [(*P(c)[0], r) for c, r in (((758, 1218), 23), ((734, 1445), 23), ((139, 1558), 14), ((134, 1588), 14), ((130, 1617), 14), ((127, 1646), 14), ((1519, 1558), 14), ((1523, 1588), 14), ((1527, 1617), 14), ((1530, 1646), 14))],
        "regions": {
            "lining": {"pos": P((780, 600), (900, 600), (830, 1000), (840, 1300), (800, 1650), (930, 1750), (740, 1750)), "neg": P((650, 800), (1000, 700), (720, 950), (940, 1000), (720, 1300), (960, 1300), (650, 1700), (1000, 1650), (830, 340))},
            "neck_facing": {"pos": P((830, 337), (735, 375), (920, 375), (830, 390)), "neg": P((690, 400), (975, 400), (780, 500), (900, 500), (600, 480), (1060, 480))},
            "hem_strip": {"pos": P((760, 1809), (850, 1809), (940, 1809)), "neg": P((640, 1840), (1040, 1840), (800, 1750), (940, 1750), (840, 1860))}},
        "landmarks": {"notch_viewer_left": P((583, 516), (620, 544), (569, 583)), "notch_viewer_right": P((1078, 519), (1040, 548), (1088, 584)), "lapel_roll_end_viewer_left": P((788, 1165)), "lapel_roll_end_viewer_right": P((872, 1165)),
                      "chest_welt_pocket": P((1003, 855), (1158, 772), (1157, 822), (1025, 805)), "hip_flap_viewer_left": P((412, 1410), (575, 1395), (560, 1484), (418, 1446)), "hip_flap_viewer_right": P((1085, 1395), (1248, 1410), (1245, 1446), (1100, 1484)),
                      "front_dart_viewer_left": P((571, 960), (551, 1375)), "front_dart_viewer_right": P((1091, 960), (1104, 1375)), "sleeve_head_viewer_left": P((400, 500)), "sleeve_head_viewer_right": P((1261, 500)),
                      "buttonholes": P((912, 1216), (938, 1441)), "lapel_buttonhole": P((1030, 610))},
    },
    "jacket_back": {
        "pos": P((650, 1000), (1000, 1250), (300, 1200), (1350, 1200), (830, 350), (220, 1650), (1440, 1650), (700, 1800), (950, 1800)), "neg": P((390, 1500), (1280, 1500), (100, 1000), (1560, 1000), (829, 200), (829, 1950)),
        "marks": [STAR_A, STAR_B],
        "buttons": [(*P(c)[0], 15) for c in ((165, 1570), (159, 1599), (154, 1628), (150, 1656), (1495, 1570), (1500, 1601), (1505, 1627), (1510, 1656))],
        "regions": {},
        "landmarks": {"centre_back_vent": P((829, 1432), (827, 1884)), "vent_stitch": P((746, 1460), (825, 1433)), "centre_back_seam_top": P((829, 392)), "collar_lower_edge": P((632, 404), (829, 389), (1030, 404)),
                      "sleeve_head_viewer_left": P((396, 500)), "sleeve_head_viewer_right": P((1263, 500)), "sleeve_vent_viewer_left": P((200, 1535), (150, 1742)), "sleeve_vent_viewer_right": P((1465, 1535), (1521, 1742))},
    },
}
