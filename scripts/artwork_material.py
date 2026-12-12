"""Three original scores for the offline Table study. Never imported by the perception model.

Time is in video frames. The evaluator alone knows the correspondence grid. This is an
authored ear/eye coordination task, not evidence that the neural model composed the scores.
"""
import math

FPS, RATE, REST = 24, 192, 8
SCENES = (
    ("prism", 5, 0), ("prism", -3, 0),
    ("tideline", 3, 3), ("tideline", -2, 3),
)
# Irregular attacks leave quiet regions and an audible decay at the end of every piece.
MOTIFS = {
    "reference": (7, [(19, 69), (31, 70), (53, 66), (76, 71), (84, 60), (108, 71), (132, 67), (142, 74)]),
    "prism": (16, [
        (18, 74), (30, 81), (38, 86), (55, 76), (62, 78), (77, 73),
        (90, 69), (102, 74), (118, 81), (130, 76), (135, 78), (143, 85),
        (166, 71), (182, 78), (198, 83), (207, 81), (218, 74),
        (242, 81), (247, 85), (258, 86), (266, 90), (279, 81), (288, 78),
        (303, 76), (322, 73), (329, 69), (341, 74),
    ]),
    "tideline": (14, [
        (21, 64), (43, 67), (56, 71), (65, 69), (83, 62),
        (109, 64), (116, 71), (132, 76), (144, 78), (157, 74),
        (179, 67), (192, 62), (202, 59), (217, 64), (232, 69),
        (255, 71), (262, 74), (276, 67), (295, 64),
    ]),
}


def hz(note):
    return round(440.0 * 2**((note-69)/12), 4)


def pattern(n, pairs):
    values = ["-"] * n
    for frame, value in pairs:
        if not 0 <= frame < n or values[frame] != "-":
            raise ValueError("invalid score")
        values[frame] = str(value)
    return '"' + " ".join(values) + '"'


def score(family, offset):
    seconds, events = MOTIFS[family]
    n = FPS*seconds
    calibration, glass = family == "reference", family == "prism"
    notes = pattern(n, ((t, hz(p)) for t, p in events))
    strengths = [round(.82 + .13*math.cos(.75*i) + .05*math.sin(.17*i), 3) for i in range(len(events))]
    accent = pattern(n, ((t, strengths[i]) for i, (t, _) in enumerate(events)))
    gestures = pattern(n, ((t+offset-REST, strengths[i]) for i, (t, _) in enumerate(events)))
    title = {"reference": "Calibration", "prism": "Glass cartography", "tideline": "After the tide"}[family]
    # Separate clocks for a gesture and a note are intentional. The delay knob is identical on all five inputs.
    lines = [f'title "{title}"', f'clock rate={RATE} duration={seconds} audio=48000 frame={FPS}',
             'tick = oscillator(freq=24, shape=square, amp=0.5, offset=0.5)',
             f'notes = steps(values={notes})', f'accent = steps(values={accent})', f'gesture = steps(values={gestures})',
             'tick -> notes.clock, accent.clock, gesture.clock',
             f'strike = envelope(attack_s={.006 if glass else .01}, decay_s=0.23, sustain=0.62, release_s={.88 if glass else 1.18})',
             'notes.gate -> strike.gate', 'stroke = math(op=mul)', 'strike -> stroke.a', 'accent.value -> stroke.b',
             'vel = to_audio()', 'stroke -> vel', 'tone = to_audio()', 'notes.value -> tone',
             'pulse = envelope(attack_s=0, decay_s=0.25, sustain=0.7, release_s=0.97)',
             'gesture.gate -> pulse.gate', 'pulseSize = math(op=mul)', 'gesture.value -> pulseSize.a', 'pulse -> pulseSize.b',
             f'lag = delay(delay_s={REST/FPS:.12f}, max_delay_s=1, mix=1, feedback=0)',
             'pulseSize -> lag.in', 'breathe = math(op=mul, b=0.34)', 'lag -> breathe.a']
    if calibration:
        lines += ['reed = oscillator(freq=0, amp=0.55)', 'tone -> reed.freq_mod',
                  'bell = math(op=mul)', 'vel -> bell.b', 'reed -> bell.a',
                  'glassL = mix()', 'glassR = mix()', 'bell -> glassL.in1, glassR.in1',
                  'thread = sweep_tube(radius=0.82, tube=0.18, sides=9, turns=2.3, height=1.1, segments=96)',
                  'eye = mesh_view(scale=0.51, hue=0.46)']
    else:
        # Frequency ratios and amplitude envelopes are separately editable. The bed is played in a
        # different time subdivision, with the upper layer speaking from a different place in the room.
        fundamentals = [38, 33, 35, 31, 35, 38] if glass else [40, 36, 43, 38, 33, 40]
        low = pattern(n, ((round(i*(n-40)/6)+6, hz(p)) for i, p in enumerate(fundamentals)))
        lines += [
            f'index = math(op=mul, b={2.012 if glass else 1.499})', 'tone -> index.a',
            f'partial = oscillator(freq=0, amp={0.23 if glass else 0.14})', 'index -> partial.freq_mod',
            f'body = oscillator(freq=0, amp={0.57 if glass else 0.52}, shape={"sine" if glass else "triangle"}, bandlimit=true)',
            'tone -> body.freq_mod',
            'glint = math(op=mul)', 'partial -> glint.a', 'vel -> glint.b', 'glint -> body.phase_mod',
            'timbre = mix(g2=0.57)', 'body -> timbre.in1', 'glint -> timbre.in2',
            'bell = math(op=mul)', 'timbre -> bell.a', 'vel -> bell.b',
            'orbit = oscillator(freq=0.125, amp=0.51, phase=0.23)',
            'panpos = to_audio()', 'orbit -> panpos',
            'room = place(y=0.91, x=0, z=0.28, room_w=6, room_d=7, room_h=3.1, absorb=0.24, head=0.46, tail=0.46)',
            'panpos -> room.x', 'bell -> room.in',
            f'low = steps(values={low})', 'tick -> low.clock',
            'bassEnv = envelope(attack_s=0.019, decay_s=0.5, sustain=0.7, release_s=2.3)', 'low.gate -> bassEnv.gate',
            'soft = slew(time_s=0.074, fall_s=0.29)', 'bassEnv -> soft.in',
            'flow = to_audio()', 'soft -> flow',
            'bassPitch = to_audio()', 'low.value -> bassPitch',
            'bass = oscillator(freq=0, shape=triangle, bandlimit=true, amp=0.38)', 'bassPitch -> bass.freq_mod',
            'fifth = math(op=mul, b=3.002)', 'bassPitch -> fifth.a', 'upper = oscillator(freq=0, amp=0.14)', 'fifth -> upper.freq_mod',
            'pad = mix()', 'bass -> pad.in1', 'upper -> pad.in2', 'cello = math(op=mul)', 'pad -> cello.a', 'flow -> cello.b',
            'mirrorL = delay(delay_s=0.3329, mix=1, feedback=0.28, max_delay_s=0.6)',
            'mirrorR = delay(delay_s=0.4993, mix=1, feedback=0.24, max_delay_s=0.6)',
            'room.right -> mirrorL.in', 'room.left -> mirrorR.in',
            'glassL = mix(g1=0.82, g2=0.26, g3=0.65, g4=0.20)',
            'glassR = mix(g1=0.82, g2=0.23, g3=0.65, g4=0.20)',
            'room.left -> glassL.in1', 'room.right -> glassR.in1',
            'mirrorL -> glassL.in2', 'mirrorR -> glassR.in2', 'cello -> glassL.in3, glassR.in3', 'bell -> glassL.in4, glassR.in4',
            'turn = oscillator(freq=0.043, shape=sine, amp=0.38, phase=0.84)',
            'light = oscillator(freq=0.08333333, amp=0.063, phase=0.65)',
        ]
        if glass:
            lines += [
                'thread = sweep_tube(radius=0.83, tube=0.062, turns=5.5, height=1.85, segments=246, sides=10)',
                'eye = mesh_view(scale=0.65, hue=0.492, shape="p + vec3(0.22 * sin(6.1 * p.z + t * 0.6), 0.20 * cos(6.1 * p.z + t * 0.6), 0.19 * sin(3.1 * p.x + t * 0.43))", colour="vec3(0.28+0.7*p.z/1.85+s1, 0.84+0.12*sin(p.z*4.0+t), 1.0-0.76*p.z/1.85)")',
            ]
        else:
            lines += [
                'thread = sweep_tube(radius=0.66, tube=0.09, turns=3.1, height=1.32, segments=183, sides=11)',
                'eye = mesh_view(scale=0.57, hue=0.06, shape="p + vec3(0.21 * cos(3.4 * p.z - t * 0.5), 0.23 * sin(2.8 * p.z + t * 0.7), 0.17 * cos(5.3 * p.y - t * 0.34))", colour="vec3(0.99-0.21*p.z, 0.37+0.55*p.z/1.32, 0.21+0.57*p.z/1.32+s1)")',
            ]
        lines += ['turn -> eye.turn', 'light -> eye.s1']
    lines += ['thread.mesh -> eye.mesh', 'breathe -> eye.scale',
              'house = audio_out(gain=0.6)', 'glassL -> house.left', 'glassR -> house.right']
    return "\n".join(lines) + "\n"


def return_path(*, disconnect=False):
    """A reusable alternative. The resonating form gates a second, delayed answer."""
    lines = ['listen = to_control(mode=rms)', 'bell -> listen.in',
             'memory = slew(time_s=0.055, fall_s=0.21)', 'listen -> memory.in',
             'relief = map_range(in_min=0, in_max=0.28, out_min=0, out_max=0.047)', 'memory -> relief.in',
             'relief -> eye.swell',
             'rebound = map_range(in_min=0, in_max=0.047, out_min=0, out_max=0.36)',
             'trace = delay(delay_s=0.25, feedback=0.18, mix=1, max_delay_s=0.6)',
             'rebound -> trace.in', 'returnGain = to_audio()', 'trace -> returnGain',
             'answer = delay(delay_s=0.25, feedback=0.1, mix=1, max_delay_s=0.4)', 'bell -> answer.in',
             'roomTone = math(op=mul)', 'returnGain -> roomTone.b', 'answer -> roomTone.a',
             'roomTone -> glassL.in5, glassR.in5']
    if not disconnect:
        lines += ['eye.swell_now -> rebound.in']
    return "\n".join(lines) + "\n"
