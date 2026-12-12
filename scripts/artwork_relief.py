"""Three new *authored* 8-second Table studies and held-back event labels.

These are small editable development scores, not a generator benchmark. Do not import
this file into the perception or timing code.
"""
from scripts.artwork_material import FPS, hz, pattern
from genesis.util import ContractError, sha256_bytes

SPLIT = 4*FPS  # the evaluator alone knows where the already aligned tail starts
N = 8*FPS

# cue, desired lag, first passage lag, exact note attacks
WORKS = {
    "salt": ("contract", 2, -4, (
        (14, 55), (23, 62), (36, 65), (43, 60), (55, 63), (70, 58), (80, 60),
        (106, 65), (113, 67), (125, 63), (146, 53), (155, 58), (169, 60))),
    "eclipse": ("darken", -2, 5, (
        (16, 67), (29, 74), (39, 72), (55, 65), (61, 63), (74, 72),
        (105, 70), (120, 63), (128, 74), (134, 67), (148, 65), (166, 60))),
    "pigment": ("colour", 0, 4, (
        (13, 48), (21, 55), (38, 60), (49, 58), (58, 65), (69, 63), (76, 60),
        (110, 57), (128, 55), (135, 60), (144, 62), (158, 65), (166, 60))),
}


def score(name, *, aligned=False):
    """Use the same graph and sample clock throughout. Vary form, gesture and instrument."""
    cue, target, early, attacks = WORKS[name]
    notes = pattern(N, ((t, hz(note)) for t, note in attacks))
    points = [(t+(target if aligned or t >= SPLIT else early), (.89, .74, 1, .83, .96)[i % 5])
              for i, (t, _) in enumerate(attacks)]
    # Preserve the identity of each gesture, even the weakest one.
    gesture = pattern(N, points)
    ratios = {"salt": 2.714, "eclipse": 1.498, "pigment": 3.011}
    lines = [
        f'title "{name.title()}"', 'clock rate=192 duration=8 audio=48000 frame=24',
        'tick = oscillator(freq=24, shape=square, amp=0.5, offset=0.5)',
        f'notes = steps(values={notes})', f'gesture = steps(values={gesture})',
        'tick -> notes.clock, gesture.clock',
        'pulse = envelope(attack_s=0, decay_s=0.07, sustain=0.74, release_s=0.12)',
        'gesture.gate -> pulse.gate', 'gestureSize = math(op=mul)', 'pulse -> gestureSize.a',
        'gesture.value -> gestureSize.b',
        'hammer = envelope(attack_s=0.002, decay_s=0.045, sustain=0.38, release_s=0.42)',
        f'body = envelope(attack_s=0.006, decay_s=0.09, sustain=0.64, release_s={.94 if name=="eclipse" else .62})',
        'notes.gate -> hammer.gate, body.gate', 'on = to_audio()', 'hammer -> on',
        'env = to_audio()', 'body -> env',
        'pitch = to_audio()', 'notes.value -> pitch',
        f'mode = math(op=mul, b={ratios[name]})', 'pitch -> mode.a',
        'rim = oscillator(freq=0, amp=0.46)', 'mode -> rim.freq_mod',
        'clack = math(op=mul)', 'rim -> clack.a', 'on -> clack.b',
        'membrane = oscillator(freq=0, amp=0.58)', 'pitch -> membrane.freq_mod',
        'clack -> membrane.phase_mod', 'base = math(op=mul)', 'membrane -> base.a', 'env -> base.b',
        'grain = noise(kind=white, amp=0.76) @audio',
        f'edge = filter(freq={2400 if name=="salt" else 890}, type=bandpass, q=2.4) @audio',
        'grain -> edge.in', 'dust = math(op=mul)', 'edge -> dust.a', 'on -> dust.b',
        f'voice = mix(g1=0.82, g2=0.42, g3={.85 if name=="salt" else .35})',
        'base -> voice.in1', 'clack -> voice.in2', 'dust -> voice.in3',
        'move = oscillator(freq=0.09375, shape=sine, phase=0.75, amp=0.64)',
        'position = to_audio()', 'move -> position',
        'hall = place(y=0.84, z=0.34, room_w=5.3, room_d=8.1, room_h=3.9, head=0.56, tail=0.58, absorb=0.23)',
        'voice -> hall.in', 'position -> hall.x',
        'house = audio_out(gain=0.64)', 'hall.left -> house.left', 'hall.right -> house.right',
    ]
    # A clipped periodic surface, an eclipsing double torus and a creased shell.
    # The third gesture intentionally changes hue with nearly constant luminance.
    if cue == "contract":
        lines += [
            'form = field_mesh(field="max(length(p)-1.1, abs(sin(4.1*p.x)*cos(4.1*p.y)+sin(4.1*p.y)*cos(4.1*p.z)+sin(4.1*p.z)*cos(4.1*p.x))-0.32)", size=1.2, res=28)',
            'eye = mesh_view(scale=0.86, colour="vec3(0.69+0.25*p.z,0.73-0.19*p.x,0.81-0.29*p.z)", light="vec3(-0.4,0.95,0.23+0.57*cos(0.79*t))")',
            'compress = math(op=mul, b=-0.33)', 'gestureSize -> compress.a', 'compress -> eye.scale',
            'spin = oscillator(freq=0.051, amp=0.37, phase=0.85)', 'spin -> eye.turn',
        ]
    elif cue == "darken":
        lines += [
            'form = field_mesh(field="min(length(vec3(length(vec3(p.x,p.y,0.0))-0.69,p.z,0.0))-0.17,length(vec3(length(vec3(p.x,p.z,0.0))-0.54,p.y,0.0))-0.11)", size=1.0, res=28)',
            'eye = mesh_view(scale=0.79, shape="p+vec3(0.0,0.17*sin(4.0*p.z+t),0.12*cos(2.0*p.x-1.2*t))", colour="vec3(1.0-0.82*s1,0.68-0.62*s1,0.21-0.17*s1)")',
            'gestureSize -> eye.s1',
        ]
    else:
        lines += [
            'form = field_mesh(field="abs(length(p) - 0.72 + 0.11*sin(7.0*p.z+2.0*p.y)*cos(5.0*p.x)) - 0.085", size=1.0, res=26)',
            'eye = mesh_view(scale=0.83, colour="vec3(0.22+0.32*s1,0.59-0.07*s1,0.78-0.25*s1)", light="n*0.9")',
            'gestureSize -> eye.s1',
        ]
    lines += ['form.mesh -> eye.mesh']
    return "\n".join(lines)+"\n"


def preview(text, media, suggestion, *, allowed):
    """A narrow synthetic editor. Return Act text only. Never submit to a project."""
    if media["media"]["score"] != sha256_bytes(text.encode()) or media["change"]:
        raise ContractError("source changed or not an original study")
    if not suggestion["proposals"]:
        return ""
    line, = [x for x in text.splitlines() if x.startswith('gesture = steps(values="')]
    original = line[len('gesture = steps(values="'):-2].split()
    if len(original) != media["screen"]["frames"] or media["screen"]["fps"] != FPS:
        raise ContractError("unknown gesture clock")
    frames = [i for i, cell in enumerate(original) if cell != "-"]
    updates = {}
    for p in suggestion["proposals"]:
        tick = p["picture"]
        delta = p["delta"]
        if type(tick) is not int or type(delta) is not int or tick not in frames or tick in updates:
            raise ContractError("no unique editable attack")
        dest = tick + delta
        if (tick not in allowed or dest not in allowed or
                any(k not in allowed for k in range(min(tick, dest), max(tick, dest)+1))):
            raise ContractError("outside approved interval")
        updates[tick] = dest
    revised = [updates.get(i, i) for i in frames]
    if not all(0 <= t < len(original) for t in revised) or any(b <= a+1 for a, b in zip(revised, revised[1:])):
        raise ContractError("collision or reordered attack")
    return 'gesture.values = ' + pattern(len(original), zip(revised, (original[i] for i in frames))) + '\n'
