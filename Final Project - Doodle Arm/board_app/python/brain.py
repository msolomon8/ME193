# Doodle Arm - the LLM "brain".
#
# The small LLM (llama.cpp on the board) turns a message into a short PLAN made of skills, e.g.
#     "Draw me a kitty and then check it"   ->   draw cat ; look
#     "Type "Hi" on the LED matrix ..."      ->   write "Hi"
#     "What's the capital of France?"        ->   refuse
# A GBNF grammar forces the model to only ever produce valid plans (so it can't invent skills or
# shapes), and keeps the output to a few tokens, which matters at ~3-4 tokens/s on the UNO Q.
#
# Memory: the last few things that happened (what was drawn, what the person drew, ...) are given to
# the model with every request, so "draw it again" / "draw what I drew" work.
import json
import os
import re
import time
import urllib.request

RUNNER = os.environ.get("DOODLE_LLM_URL", "http://llamacpp-models-runner:9999/v1/chat/completions")  # the board
DEFAULT_MODEL = "Qwen3.5-0.8B-Q4_0"

# Things the arm can draw. The first 16 are Quick, Draw! classes, so the camera's CNN can check them;
# heart and the shapes after it are hand-made (12/10: smiley face removed, simple shapes added).
SHAPES = ["apple", "cat", "cloud", "dog", "envelope", "fish", "flower", "house", "ice cream",
          "lightning", "moon", "mountain", "star", "sun", "tree", "umbrella", "heart",
          "circle", "square", "triangle", "diamond", "spiral", "wave", "boat", "balloon", "leaf", "mushroom"]

# Few-shot examples, sent as earlier chat turns (small models copy these much better than a list).
EXAMPLES = [
    ("draw me a kitty", "draw cat"),
    ('Type "Hi" on the LED matrix and tell me when you are done', 'write "Hi"'),
    ("what's 2+2", "refuse"),
    ("can you sketch a house and then see if it looks right", "draw house ; look"),
    ("draw a giraffe", "cant giraffe"),
    ("what did I draw?", "guess"),
    ("tell me a joke", "refuse"),
    ("let's play a game", "quiz"),
    ("what is your yaw", "yaw"),
    ("draw a boat", "cant boat"),
    ("drive forward", "refuse"),
    ("(memory: you drew a fish) draw it again", "draw fish"),
    ("put ok on the screen", 'write "ok"'),
    ("what can you do", "help"),
    ("write me a poem about cats", "refuse"),
    ("are you busy?", "status"),
    ("draw anything you want", "draw random"),
    ("you draw and I will guess", "quiz"),
    ("what is on my card?", "guess"),
]

# Words people use for each shape (for the plan check below).
SYNONYMS = {
    "apple": ["apple"], "cat": ["cat", "kitty", "kitten"], "cloud": ["cloud"],
    "dog": ["dog", "puppy", "doggy", "pup"], "envelope": ["envelope", "letter", "mail"],
    "fish": ["fish"], "flower": ["flower", "rose", "daisy", "tulip"], "house": ["house", "home", "hut", "cabin"],
    "ice cream": ["ice cream", "icecream", "cone"], "lightning": ["lightning", "bolt", "thunder"],
    "moon": ["moon", "crescent"], "mountain": ["mountain", "hill", "peak"],
    "star": ["star"], "sun": ["sun"], "tree": ["tree"], "umbrella": ["umbrella"], "heart": ["heart", "love"],
    "circle": ["circle", "ring", "round"], "square": ["square", "box", "rectangle"], "triangle": ["triangle"],
    "diamond": ["diamond", "rhombus", "gem"], "spiral": ["spiral", "swirl", "snail", "coil"],
    "wave": ["wave", "waves", "squiggle", "zigzag", "ocean"], "boat": ["boat", "sailboat", "ship", "sail"],
    "balloon": ["balloon"], "leaf": ["leaf", "leaves"], "mushroom": ["mushroom", "toadstool"],
}
RANDOM_WORDS = re.compile(r"\b(something|anything|surprise|random|whatever|you choose|your choice)\b")
MEMORY_WORDS = re.compile(r"\b(it|again|same|that|what i drew|mine|last|previous)\b")
MATRIX_WORDS = re.compile(r"\b(matrix|screen|display|led|leds|type|show|put|say)\b")

# skill -> what it does (used in the prompt and the help text)
SKILLS = {
    "draw": "draw <thing> with the pen arm",
    "write": 'write "<text>" on the LED matrix',
    "look": "look at my own drawing with the camera and say what it looks like",
    "guess": "look at the person's card and guess what they drew",
    "quiz": "secretly draw something for the person to guess",
    "yaw": "report the arm's angle and the IMU readings",
    "status": "say what I'm doing",
    "home": "move the arm back to its resting spot",
    "stop": "stop drawing",
    "recall": "say what has been drawn so far",
    "hello": "say hello",
    "help": "list what I can do",
}

_shape_alts = " | ".join(f'"{s}"' for s in SHAPES + ["random"])
GRAMMAR = rf'''
root   ::= step ( " ; " step ){{0,2}}
step   ::= draw | write | cant | simple | "refuse"
draw   ::= "draw " shape
shape  ::= {_shape_alts}
write  ::= "write \"" [^"\n;]{{1,40}} "\""
cant   ::= "cant " [a-z ]{{1,20}}
simple ::= "look" | "guess" | "quiz" | "yaw" | "status" | "home" | "stop" | "recall" | "hello" | "help"
'''

SYSTEM = f"""You are the planner for Doodle Arm, a small robot arm that draws with a pen.
Turn the user's message into a plan of 1 to 3 steps separated by " ; ".
Steps:
- draw X: draw one of: {", ".join(SHAPES)}. "random" = anything.
- cant X: they asked to draw a thing that is not in that list.
- write "TEXT": show TEXT on the LED matrix.
- look: check my own drawing with the camera.
- guess: guess what the person drew on their card.
- quiz: secretly draw something for the person to guess.
- yaw: report arm angle / IMU / tilt.
- status: say what I am doing.
- home: park the arm. stop: stop drawing.
- recall: say what has been drawn.
- hello, help.
- refuse: anything else (questions, math, chat, moving around, other tasks).
Use the memory for "it", "again", "the same".
Only add more steps when the user asks for more than one thing."""


class Brain:
    def __init__(self, model=DEFAULT_MODEL, url=RUNNER, timeout=120):
        self.model, self.url, self.timeout = model, url, timeout
        self.memory = []          # short notes like "you drew a cat", newest last
        self.last_timing = {}
        self.last_plan = ""

    def remember(self, note):
        self.memory = (self.memory + [note])[-4:]

    def plan_text(self, message):
        """Ask the LLM. Returns the raw plan string, e.g. 'draw cat ; look'."""
        mem = f"(memory: {'; '.join(self.memory)}) " if self.memory else ""
        body = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": 40,
            "cache_prompt": True,          # the system prompt is only processed once
            "grammar": GRAMMAR,
            "messages": [{"role": "system", "content": SYSTEM}]
                        + [m for q, a in EXAMPLES for m in ({"role": "user", "content": q},
                                                            {"role": "assistant", "content": a})]
                        + [{"role": "user", "content": mem + message.strip()[:200]}],
        }
        req = urllib.request.Request(self.url, json.dumps(body).encode(), {"Content-Type": "application/json"})
        t = time.time()
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            out = json.load(r)
        self.last_timing = dict(out.get("timings", {}), wall_s=round(time.time() - t, 2))
        self.last_plan = out["choices"][0]["message"]["content"].strip()
        return self.last_plan

    def plan(self, message):
        """Returns a list of (skill, arg) steps: the LLM's plan, then checked against the message."""
        return fast_path(message) or check_plan(message, parse_plan(self.plan_text(message)))


def _thing_asked_for(msg):
    """The noun after 'draw a ...' etc., e.g. 'draw me a giraffe please' -> 'giraffe'."""
    m = re.search(r"\b(?:draw|sketch|make|doodle|picture of|paint)\s+(?:me\s+)?(?:(?:a|an|the|some|little|big)\s+)*([a-z][a-z ]{0,19})", msg)
    if not m:
        return None
    words = [w for w in m.group(1).split() if w not in ("please", "for", "on", "and", "then", "now")]
    return words[0] if words else None


# Domain check: a step is only kept if the message has a word that goes with that skill. This
# catches out-of-domain questions the model squeezed into some skill ("who won the world cup" -> quiz)
# and extra steps nobody asked for ("doodle a flower" -> "draw flower ; look").
CUES = {
    "look": r"look|check|see|camera|right|good|correct|recogni|how did|turn out|your (own )?drawing",
    "guess": r"guess|my card|i drew|i made|my drawing|my picture|what did i|on my",
    "quiz": r"game|play|quiz|riddle|guess",
    "yaw": r"yaw|angle|imu|tilt|level|orientation|pitch|roll|sensor|bump|gyro|accel|where is your arm|heading",
    "status": r"status|doing|busy|done|ready|working|finished|progress|state",
    "home": r"home|park|rest|reset|back|retract",
    "stop": r"stop|halt|cancel|enough|freeze|abort",
    "recall": r"drawn|so far|before|history|remember|recall|what did you|what have you|earlier|last",
    "hello": r"\bhi\b|hello|hey|greetings|morning|afternoon|evening|\byo\b|howdy",
    "help": r"help|what can you|commands|abilities|how do i|options|what do you do|instructions|which (things|shapes|pictures)|what (things|shapes|pictures)",
}


# Handled in code BEFORE the LLM: instant, and never depends on the model (stop is a safety command).
FAST = {"stop": re.compile(r"^\W*(stop|halt|freeze|cancel|abort)\W*$", re.I),
        "status": re.compile(r"^\W*/?status\W*$", re.I)}


def fast_path(message):
    for skill, rx in FAST.items():
        if rx.match(message.strip()):
            return [(skill, "")]
    return None


# The PERSON's drawing: "what did I draw", "I drew", "my card". A draw step here is the model
# grabbing the word "draw" (seen 12/8: "what did i draw" -> "draw random"); it means guess.
PERSON_DRAWING = re.compile(r"\bwhat (did|have|do) i (just )?(draw|drawn|sketch|sketched|doodle|doodled|make|made)\b"
                            r"|\bi (just )?(drew|sketched|doodled)\b|\bmy (card|drawing|doodle|sketch|picture)\b"
                            r"|\bwhat i (drew|made|sketched)\b")


# Who guesses? The model picks 'quiz' for almost any "guess" (seen 12/11: "guess what i drew" -> quiz).
# YOU_GUESS = the person draws and the ROBOT guesses (skill guess); ME_GUESS = the robot draws, the person guesses (quiz).
YOU_GUESS = re.compile(r"\b(can|could|will|would) you (try to )?guess|\byou guess|\bguess what i\b|\bguess (my|what('s| is) on my)\b"
                       r"|\bi('m| am|'ll| will)? ?(going to |gonna |about to )?(draw|drew|sketch|sketched|doodle|doodled|made|make)\b")
ME_GUESS = re.compile(r"\blet me guess|\bi('ll| will| can|'m going to|'m gonna| want to| get to)? guess\b|\bfor me to guess"
                      r"|\bme guess|\byou draw\b|\bsecret|\bquiz me|\bmake me guess")
CHECK_OWN = re.compile(r"\b(check|look at|inspect|examine)\b")


def _shape_for(thing):
    """'sailboat' -> 'boat', 'box' -> 'square': the shape whose synonyms include this word (or None)."""
    if not thing:
        return None
    return next((k for k, ws in SYNONYMS.items() if thing in ws or thing.rstrip("s") in ws), None)


def check_plan(message, steps):
    """The small model sometimes forces a request into the nearest skill (e.g. 'draw a giraffe' ->
    'draw fish', 'write me an essay' -> 'write "essay"'). These rules catch that. Each step is
    kept, fixed or dropped; if nothing is left, the request is refused."""
    msg = message.lower()
    out = []
    for skill, arg in steps:
        if skill == "draw" and PERSON_DRAWING.search(msg) and not _thing_asked_for(msg):
            skill, arg = "guess", ""         # about the person's drawing, not a request to draw
        if (skill == "draw" and not _thing_asked_for(msg)
                and re.search(r"what (can|do|could) you|which (things|shapes|pictures)|what (things|shapes|pictures)", msg)):
            skill, arg = "help", ""          # 'what can you draw?' is a question, not a request (seen 12/10)
        if skill in ("quiz", "guess", "draw") and YOU_GUESS.search(msg) and re.search(r"guess|what('s| is) (on|in)", msg) \
                and not ME_GUESS.search(msg):
            skill, arg = "guess", ""         # the person drew it, the robot guesses
        elif skill == "guess" and ME_GUESS.search(msg) and not YOU_GUESS.search(msg):
            skill, arg = "quiz", ""          # the robot draws, the person guesses
        if skill in ("recall", "quiz", "refuse") and CHECK_OWN.search(msg) and not PERSON_DRAWING.search(msg):
            skill, arg = "look", ""          # "check the cat" = look at my own drawing (seen 12/11: -> recall -> refused)
        if skill == "guess":
            pass
        elif skill == "draw" and arg == "random" and not RANDOM_WORDS.search(msg):
            thing = _thing_asked_for(msg)
            if _shape_for(thing):
                arg = _shape_for(thing)      # 'draw a sailboat' -> 'draw random': we do know that one (boat)
            elif thing:
                skill, arg = "cant", thing   # 'draw a giraffe' -> 'draw random' is not what they asked
        elif skill == "draw" and arg != "random":
            named = any(re.search(rf"\b{re.escape(w)}", msg) for w in SYNONYMS.get(arg, [arg]))
            if not (named or MEMORY_WORDS.search(msg)):
                if RANDOM_WORDS.search(msg):
                    arg = "random"
                else:
                    thing = _thing_asked_for(msg)
                    if _shape_for(thing):
                        arg = _shape_for(thing)          # 'draw a snail' -> 'draw cat': fix it to spiral
                    else:
                        skill, arg = ("cant", thing) if thing else ("draw", "random")
        elif skill == "cant":
            known = [k for k, ws in SYNONYMS.items() if any(re.search(rf"\b{re.escape(w)}\b", arg) for w in ws)]
            if known:                        # 'cant sun', but sun IS on the list
                skill, arg = "draw", known[0]
        elif skill in CUES and not re.search(CUES[skill], msg):
            continue                         # no word in the message points to this skill
        elif skill == "write":
            if not (MATRIX_WORDS.search(msg) or '"' in message or "\u201c" in message):
                continue                     # 'write me an essay' is not a matrix request
        if (skill, arg) not in out:          # no repeated steps ('home ; home ; home')
            out.append((skill, arg))
    return out or [("refuse", "")]


def parse_plan(text):
    steps = []
    for part in text.split(";"):
        part = part.strip()
        if not part:
            continue
        m = re.match(r'write\s+"(.*)"$', part)
        if m:
            steps.append(("write", m.group(1)))
            continue
        skill, _, arg = part.partition(" ")
        steps.append((skill, arg.strip()))
    return steps or [("refuse", "")]
