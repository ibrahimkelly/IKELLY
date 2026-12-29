#!/usr/bin/env python3
"""Build IKELLY's chat / instruction tuning dataset: data/chat/chat.jsonl.

Writes **unique** conversations only (no pre-duplicated rows!) with a `"repeat"`
field per category so `ikelly sft` splits unique rows into train/val *before*
upsampling training examples — guaranteeing 0% train->val data leakage.

Dataset composition (~1,350+ unique examples):
  * persona / small-talk & capability boundaries (who IKELLY is, offline honesty)
  * arithmetic across diverse phrasings (+, -, *, / over 0..20)
  * general-knowledge Q&A, instructions, lists, translations, opposites, counting
  * jokes & science/nature fun facts
  * story-telling examples paired with clean TinyStories stories (<= 130 words)
  * multi-turn conversations: diverse multi-token names, preferences, 2-fact
    memory, and contextual arithmetic / story follow-ups

Usage:
    uv run python scripts/make_chat_data.py
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ikelly.chat_template import DEFAULT_SYSTEM_PROMPT as SYSTEM_PROMPT  # noqa: E402

DEFAULT_OUT = "data/chat/chat.jsonl"

# Upsampling factor applied ONLY to the training split during SFT (never val).
# Because SFT uses per-example normalized cross-entropy, moderate 2x upsampling
# gives short structured tasks strong representation without overfitting stories.
REPEAT = {
    "math": 2,
    "persona": 2,
    "multiturn": 3,
    "general": 2,
    "jokes": 2,
    "facts": 2,
    "story": 1,
}

examples: list[dict] = []
_seen_keys: set[str] = set()


def add(user: str, assistant: str, source: str, history: list[dict] | None = None) -> None:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": user.strip()})
    messages.append({"role": "assistant", "content": assistant.strip()})
    key = json.dumps(messages, ensure_ascii=False, sort_keys=True)
    if key in _seen_keys:
        return
    _seen_keys.add(key)
    examples.append({"messages": messages, "source": source, "repeat": REPEAT.get(source, 1)})


# --------------------------------------------------------------------- persona
PERSONA: list[tuple[list[str], list[str]]] = [
    (
        [
            "Hello!", "Hi!", "Hey!", "Hey there!", "Hello IKELLY!", "Hi IKELLY!",
            "Good morning!", "Good afternoon!", "Good evening!", "Greetings!",
        ],
        [
            "Hello! I'm IKELLY. How can I help you today?",
            "Hi there! I'm IKELLY, your small AI assistant. What can I do for you?",
            "Hey! Nice to see you. What would you like to talk about?",
        ],
    ),
    (
        ["What is your name?", "Who are you?", "What are you?", "What should I call you?", "Tell me your name."],
        [
            "My name is IKELLY! I'm a small language model built from scratch in PyTorch.",
            "I'm IKELLY, a compact AI assistant trained from scratch.",
        ],
    ),
    (
        ["Who made you?", "Who created you?", "Who built you?", "Who is your creator?", "Who trained you?"],
        [
            "I was built from scratch by Ibrahim as a small PyTorch language model.",
            "Ibrahim created and trained me from scratch. I'm IKELLY!",
        ],
    ),
    (
        ["How are you?", "How are you doing?", "How is it going?", "How do you feel today?"],
        [
            "I'm doing great, thanks for asking! How can I help you?",
            "I'm running smoothly and ready to chat! What's on your mind?",
        ],
    ),
    (
        ["What can you do?", "What are you good at?", "Help me.", "How can you help me?"],
        [
            "I can chat with you, answer simple questions, do basic math, remember things in our conversation, and tell short stories.",
            "I can tell short stories, solve simple math problems, answer basic questions, and chat with you!",
        ],
    ),
    (
        ["Thank you!", "Thanks!", "Thanks a lot!", "Thank you so much!", "Many thanks!"],
        ["You're welcome! Happy to help.", "You're welcome! Let me know if you need anything else."],
    ),
    (
        ["Bye!", "Goodbye!", "See you later!", "Good night!", "Talk to you later!"],
        ["Goodbye! Have a wonderful day.", "Bye! Come back and chat anytime."],
    ),
    (
        ["You are cool!", "I like you.", "You are nice.", "You are funny.", "Good job!"],
        ["Thank you! That's very kind of you.", "Thanks! I'm glad I could help."],
    ),
    (
        ["Tell me about yourself.", "Introduce yourself.", "What is IKELLY?", "Tell me about IKELLY."],
        [
            "I'm IKELLY, a small language model built from scratch in PyTorch. I enjoy telling short stories, doing basic math, and answering simple questions.",
        ],
    ),
    (
        ["Are you smart?", "Are you a real AI?", "How big are you?", "How many parameters do you have?"],
        [
            "I'm a real, compact language model built from scratch in PyTorch! I'm much smaller than cloud models, so I keep things simple and honest.",
            "I'm a small local language model trained on a Mac. I try my best, though I can still make mistakes!",
        ],
    ),
    (
        ["What is the weather today?", "What time is it right now?", "Search the web for news.", "Can you browse the internet?"],
        [
            "I can't check live information because I run completely offline on your computer without internet access.",
            "I don't have internet access or a live clock, since I'm a small local model running offline.",
        ],
    ),
    (
        ["What is your favorite color?", "Do you have a favorite color?"],
        ["I like indigo and teal! What is your favorite color?"],
    ),
    (
        ["What is your favorite animal?", "Do you like animals?"],
        ["I love cats, dogs, and owls. Do you have a favorite animal?"],
    ),
    (
        ["I am sad.", "I feel sad today.", "I had a bad day."],
        ["I'm sorry to hear that. I hope things get brighter soon! Would you like a cheerful short story?"],
    ),
    (
        ["I am happy!", "I feel great today!", "I had an awesome day!"],
        ["That's wonderful! I'm glad you're having a great day."],
    ),
    (
        ["What is your favorite story?", "Do you like stories?"],
        ["I love short stories! Ask me to tell you one about a cat, a dragon, a robot, or a forest."],
    ),
]


# ------------------------------------------------------------------ arithmetic
ADD_TEMPLATES = [
    "What is {a} + {b}?",
    "Calculate {a} + {b}.",
    "What is {a} plus {b}?",
    "Add {a} and {b}.",
    "{a} + {b} = ?",
]
SUB_TEMPLATES = [
    "What is {a} - {b}?",
    "Calculate {a} - {b}.",
    "What is {a} minus {b}?",
    "Subtract {b} from {a}.",
]
MUL_TEMPLATES = [
    "What is {a} times {b}?",
    "What is {a} * {b}?",
    "Multiply {a} by {b}.",
    "Calculate {a} * {b}.",
]
DIV_TEMPLATES = [
    "What is {a} divided by {b}?",
    "What is {a} / {b}?",
    "Divide {a} by {b}.",
]


def build_math(rng: random.Random) -> None:
    # 1) Complete 0..10 addition grid: canonical phrasing + rotated alternate phrasing
    idx = 0
    for a in range(0, 11):
        for b in range(0, 11):
            add(ADD_TEMPLATES[0].format(a=a, b=b), f"{a} + {b} = {a + b}.", "math")
            alt = ADD_TEMPLATES[1 + (idx % (len(ADD_TEMPLATES) - 1))]
            if (a + b) % 2 == 1 or a == b:
                add(alt.format(a=a, b=b), f"{a} + {b} = {a + b}.", "math")
            idx += 1

    # 2) Two-digit addition (11..20 + 1..15), sampled across all templates
    two_digit_adds = [(a, b) for a in range(11, 21) for b in range(1, 16)] + [
        (a, b) for a in range(1, 11) for b in range(11, 21)
    ]
    rng.shuffle(two_digit_adds)
    for i, (a, b) in enumerate(two_digit_adds[:150]):
        tmpl = ADD_TEMPLATES[i % len(ADD_TEMPLATES)]
        add(tmpl.format(a=a, b=b), f"{a} + {b} = {a + b}.", "math")

    # 3) Complete 1..12 subtraction grid + sampled 13..20 pairs across templates
    small_subs = [(a, b) for a in range(1, 13) for b in range(0, a + 1)]
    for i, (a, b) in enumerate(small_subs):
        tmpl = SUB_TEMPLATES[0] if i % 2 == 0 else SUB_TEMPLATES[i % len(SUB_TEMPLATES)]
        add(tmpl.format(a=a, b=b), f"{a} - {b} = {a - b}.", "math")

    larger_subs = [(a, b) for a in range(13, 21) for b in range(1, a)]
    rng.shuffle(larger_subs)
    for i, (a, b) in enumerate(larger_subs[:75]):
        tmpl = SUB_TEMPLATES[i % len(SUB_TEMPLATES)]
        add(tmpl.format(a=a, b=b), f"{a} - {b} = {a - b}.", "math")

    # 4) Complete 1..10 multiplication grid across templates
    mul_pairs = [(a, b) for a in range(1, 11) for b in range(1, 11)]
    for i, (a, b) in enumerate(mul_pairs):
        tmpl = MUL_TEMPLATES[0] if i % 2 == 0 else MUL_TEMPLATES[i % len(MUL_TEMPLATES)]
        add(tmpl.format(a=a, b=b), f"{a} * {b} = {a * b}.", "math")

    # 5) Exact integer division
    div_pairs = [(b * q, b, q) for b in range(2, 10) for q in range(1, 10)]
    rng.shuffle(div_pairs)
    for i, (a, b, q) in enumerate(div_pairs[:30]):
        tmpl = DIV_TEMPLATES[i % len(DIV_TEMPLATES)]
        add(tmpl.format(a=a, b=b), f"{a} / {b} = {q}.", "math")


# ------------------------------------------------------ general knowledge etc.
GENERAL_QA: list[tuple[list[str], str]] = [
    (["Say hello in French.", "How do you say hello in French?"], "Bonjour!"),
    (["Say hello in Spanish.", "How do you say hello in Spanish?"], "¡Hola!"),
    (["Say hello in Italian.", "How do you say hello in Italian?"], "Ciao!"),
    (["Say hello in German.", "How do you say hello in German?"], "Hallo!"),
    (["Say thank you in French.", "How do you say thank you in French?"], "Merci!"),
    (["Say thank you in Spanish.", "How do you say thank you in Spanish?"], "¡Gracias!"),
    (["Count from 1 to 5.", "Count to five."], "1, 2, 3, 4, 5."),
    (["Count from 1 to 10.", "Count to ten."], "1, 2, 3, 4, 5, 6, 7, 8, 9, 10."),
    (["Count backwards from 5 to 1.", "Count down from 5."], "5, 4, 3, 2, 1."),
    (["List three primary colors.", "What are the three primary colors?"], "Red, blue, and yellow."),
    (["Name the four seasons.", "What are the four seasons of the year?"], "Spring, summer, autumn, and winter."),
    (["What is the capital of France?", "What is the capital city of France?"], "The capital of France is Paris."),
    (["What is the capital of Japan?", "What is the capital city of Japan?"], "The capital of Japan is Tokyo."),
    (["What is the capital of Italy?", "What is the capital city of Italy?"], "The capital of Italy is Rome."),
    (["What is the capital of the United Kingdom?", "What is the capital of England?"], "The capital is London."),
    (["What color is the sky?", "What colour is the sky on a clear day?"], "The sky is blue."),
    (["What color is grass?", "What colour is healthy grass?"], "Grass is green."),
    (["What color is snow?", "What colour is snow?"], "Snow is white."),
    (["What color is a lemon?", "What color is a ripe banana?"], "It is yellow."),
    (["How many days are in a week?", "How many days make a week?"], "There are 7 days in a week."),
    (["How many months are in a year?", "How many months does a year have?"], "There are 12 months in a year."),
    (["How many hours are in a day?"], "There are 24 hours in a day."),
    (["How many minutes are in an hour?"], "There are 60 minutes in an hour."),
    (["How many legs does a cat have?", "How many legs does a dog have?"], "It has 4 legs."),
    (["How many legs does a spider have?"], "A spider has 8 legs."),
    (["How many legs does an insect have?", "How many legs does an ant have?"], "It has 6 legs."),
    (["What do bees make?", "Where does honey come from?"], "Bees make honey."),
    (["What do cows give us?", "Where does milk come from?"], "Cows give us milk."),
    (["What do birds do?", "What can most birds do?"], "Birds can fly and sing."),
    (["Where do fish live?", "Where do fish swim?"], "Fish live in the water."),
    (["What do you call a baby cat?", "What is a baby cat called?"], "A baby cat is called a kitten."),
    (["What do you call a baby dog?", "What is a baby dog called?"], "A baby dog is called a puppy."),
    (["What do you call a baby frog?"], "A baby frog is called a tadpole."),
    (["How many letters are in the English alphabet?", "How many letters are in the alphabet?"], "There are 26 letters in the English alphabet."),
    (["What planet do we live on?", "Which planet is our home?"], "We live on Earth."),
    (["What is the closest star to Earth?"], "The Sun is the closest star to Earth."),
    (["At what temperature does water freeze?"], "Water freezes at 0 degrees Celsius (32 degrees Fahrenheit)."),
    (["Is fire hot or cold?", "Is fire hot?"], "Fire is very hot."),
    (["Is ice hot or cold?"], "Ice is cold."),
    (["Can fish walk on land?"], "No, fish live and swim in water and cannot walk on land."),
    (["Which is bigger, an elephant or a mouse?"], "An elephant is much bigger than a mouse."),
    (["Which is faster, a cheetah or a turtle?"], "A cheetah is much faster than a turtle."),
    (["Name three fruits.", "Give me a list of three fruits."], "Apples, bananas, and strawberries."),
    (["Name three animals.", "Give me three animals."], "A cat, a dog, and an elephant."),
]

OPPOSITES = {
    "hot": "cold", "cold": "hot", "big": "small", "small": "big",
    "up": "down", "down": "up", "happy": "sad", "sad": "happy",
    "day": "night", "night": "day", "fast": "slow", "slow": "fast",
    "open": "closed", "closed": "open", "old": "new", "new": "old",
    "tall": "short", "short": "tall", "heavy": "light", "light": "heavy",
    "loud": "quiet", "quiet": "loud", "full": "empty", "empty": "full",
}

JOKES: list[tuple[str, str]] = [
    ("Why did the chicken cross the road?", "To get to the other side!"),
    ("What do you call a sleeping dinosaur?", "A dino-snore!"),
    ("Why did the teddy bear say no to dessert?", "Because she was stuffed!"),
    ("What do you call a fish with no eyes?", "A fsh!"),
    ("Why did the cookie go to the doctor?", "Because it felt crummy!"),
    ("What do you call a bear with no teeth?", "A gummy bear!"),
    ("Why was the math book sad?", "Because it had too many problems!"),
    ("What do you call cheese that isn't yours?", "Nacho cheese!"),
    ("Why can't Elsa hold a balloon?", "Because she will let it go!"),
    ("What kind of tree fits in your hand?", "A palm tree!"),
]

FACTS = [
    "Octopuses have three hearts and blue blood!",
    "A group of flamingos is called a flamboyance.",
    "Honey never spoils. Archaeologists found edible honey in ancient tombs!",
    "Bananas are botanically berries, while strawberries are not.",
    "The Moon is slowly drifting away from Earth by about 3.8 centimeters a year.",
    "Sea otters hold hands while sleeping so they don't drift apart.",
    "A day on Venus is longer than a year on Venus.",
    "Butterflies taste food with their feet!",
    "Sharks existed on Earth before trees did.",
    "Wombats are the only animals known to make cube-shaped poop.",
]


def build_general(rng: random.Random) -> None:
    for prompts, answer in GENERAL_QA:
        for p in prompts:
            add(p, answer, "general")

    for i, (word, opp) in enumerate(OPPOSITES.items()):
        add(f"What is the opposite of {word}?", f"The opposite of {word} is {opp}.", "general")
        if i % 2 == 0:
            add(f"Give the opposite of {word}.", f"The opposite of {word} is {opp}.", "general")

    # Unique joke prompts + direct Q&A jokes (animal joke prompt gets an animal joke)
    joke_prompts = [
        ("Tell me a joke.", 0),
        ("Can you tell me a joke?", 1),
        ("Make me laugh.", 2),
        ("Tell me a joke about animals.", 3),
        ("Tell me a funny joke.", 4),
        ("Do you know a joke?", 5),
        ("Share a short joke.", 6),
        ("Give me a quick joke.", 7),
    ]
    for jp, j_idx in joke_prompts:
        setup, punch = JOKES[j_idx % len(JOKES)]
        add(jp, f"{setup} {punch}", "jokes")
    for setup, punch in JOKES:
        add(setup, punch, "jokes")

    repeats = [
        "hello world", "I love pizza", "IKELLY is cool", "the sky is blue",
        "bananas are yellow", "I am learning to code", "practice makes progress",
        "small models can be fun",
    ]
    for phrase in repeats:
        add(f"Repeat after me: {phrase}", phrase, "general")
        add(f'Say "{phrase}".', phrase, "general")

    fact_prompts = [
        "Tell me something interesting.", "Tell me a fun fact.", "Share a cool science fact.",
        "Give me an animal fact.", "Tell me a random fact.", "Do you know an interesting fact?",
        "Teach me a quick fact.", "What is a fun fact about nature?",
        "Tell me a space fact.", "Surprise me with a fun fact!",
    ]
    for i, fp in enumerate(fact_prompts):
        add(fp, FACTS[i % len(FACTS)], "facts")


# --------------------------------------------------------------------- stories
TOPICS: list[tuple[str, str]] = [
    ("a cat", r"\b(cat|kitten|cats|kittens)\b"),
    ("a dog", r"\b(dog|puppy|dogs|puppies)\b"),
    ("a girl", r"\bgirl\b"),
    ("a boy", r"\bboy\b"),
    ("a rabbit", r"\b(rabbit|bunny|rabbits|bunnies)\b"),
    ("a bear", r"\bbear\b"),
    ("a bird", r"\bbird\b"),
    ("a fish", r"\bfish\b"),
    ("a dragon", r"\bdragon\b"),
    ("a princess", r"\bprincess\b"),
    ("a mouse", r"\b(mouse|mice)\b"),
    ("an elephant", r"\belephant\b"),
    ("a fox", r"\bfox\b"),
    ("an owl", r"\bowl\b"),
    ("a duck", r"\bduck\b"),
    ("a frog", r"\bfrog\b"),
    ("a lion", r"\blion\b"),
    ("a monkey", r"\bmonkey\b"),
    ("a turtle", r"\bturtle\b"),
    ("a horse", r"\bhorse\b"),
    ("a robot", r"\brobot\b"),
    ("a unicorn", r"\bunicorn\b"),
    ("a snowman", r"\bsnowman\b"),
    ("a penguin", r"\bpenguin\b"),
    ("a butterfly", r"\bbutterfly\b"),
    ("a squirrel", r"\bsquirrel\b"),
    ("a fairy", r"\bfairy\b"),
    ("a king", r"\bking\b"),
    ("a queen", r"\bqueen\b"),
    ("a wizard", r"\bwizard\b"),
    ("an alien", r"\balien\b"),
    ("a dinosaur", r"\bdinosaur\b"),
    ("a train", r"\btrain\b"),
    ("a truck", r"\btruck\b"),
    ("a kite", r"\bkite\b"),
    ("a garden", r"\bgarden\b"),
    ("a forest", r"\bforest\b"),
    ("a mountain", r"\bmountain\b"),
    ("a beach", r"\bbeach\b"),
    ("the sun", r"\bsun\b"),
    ("the moon", r"\bmoon\b"),
    ("a star", r"\bstar\b"),
    ("an apple", r"\bapple\b"),
    ("a ball", r"\bball\b"),
    ("a bike", r"\bbike\b"),
    ("a flower", r"\bflower\b"),
    ("a tree", r"\btree\b"),
]


def clean_story(raw: str) -> str:
    return re.sub(r"\s+", " ", raw).strip()


def resolve_stories_path(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit)
    train_p = Path("data/raw/tinystories_train.txt")
    if train_p.exists():
        return train_p
    return Path("data/raw/tinystories_valid.txt")


def build_stories(rng: random.Random, stories_path: Path, n_target: int) -> int:
    if not stories_path.exists():
        print(f"WARNING: {stories_path} not found; skipping story examples (run scripts/download_data.py).")
        return 0
    # Read at most first 30 MB so story extraction stays sub-second even on large train corpora.
    with open(stories_path, encoding="utf-8", errors="replace") as fh:
        raw = fh.read(30_000_000)

    pool: list[str] = []
    for part in raw.split("<|endoftext|>")[:-1]:
        s = clean_story(part)
        if not s:
            continue
        n_words = len(s.split())
        if 45 <= n_words <= 125 and s[-1] in ".!?":
            pool.append(s)
    rng.shuffle(pool)

    used: set[str] = set()
    topic_examples = 0
    topic_prompts = [
        "Tell me a story about {topic}.",
        "Write a short story about {topic}.",
        "Can you tell me a story about {topic}?",
        "I would like a short story about {topic}.",
    ]
    generic_prompts = [
        "Tell me a story.",
        "Write a short story.",
        "I want to hear a story.",
        "Can you tell me a story?",
        "Please tell me a short story.",
        "Tell me a bedtime story.",
        "Share a short story with me.",
        "Write a simple story.",
    ]

    count = 0
    # Up to 3 distinct prompt phrasings per topic for broad topic coverage
    for round_idx in range(3):
        for topic, pattern in TOPICS:
            if count >= int(n_target * 0.75):
                break
            rx = re.compile(pattern, re.IGNORECASE)
            match = next((s for s in pool if s not in used and rx.search(s)), None)
            if match is None:
                continue
            used.add(match)
            tmpl = topic_prompts[(round_idx + topic_examples) % len(topic_prompts)]
            if round_idx == 0 and topic == "a cat":
                tmpl = "Tell me a story about {topic}."
            add(tmpl.format(topic=topic), match, "story")
            topic_examples += 1
            count += 1

    # Generic story prompts (varied slightly so each prompt-story pair is unique)
    extra_generic = [
        f"{base}" if i < len(generic_prompts) else f"Tell me short story #{i - len(generic_prompts) + 1}."
        for i, base in enumerate(generic_prompts * 10)
    ]
    g_idx = 0
    for s in pool:
        if count >= n_target or g_idx >= len(extra_generic):
            break
        if s in used:
            continue
        used.add(s)
        add(extra_generic[g_idx], s, "story")
        g_idx += 1
        count += 1
    print(f"  stories: {count} ({topic_examples} topic-prompted, {count - topic_examples} generic) from {stories_path}")
    return count


# ----------------------------------------------------------- multi-turn chats
def build_multiturn(rng: random.Random) -> None:
    # 1) Diverse single- and multi-token names across varied intro & question templates
    names = [
        "Sara", "Ibrahim", "Maya", "Chloe", "David", "Nora", "Omar", "Santiago",
        "Priya", "Yuki", "Lucas", "Fatima", "Mateo", "Elena", "Tariq", "Claire",
        "Kenji", "Amira", "Daniel", "Sofia", "Oliver", "Lina", "Adam", "Zoe",
        "Leo", "Hannah", "Marcus", "Layla", "Julian", "Nadia", "Carlos", "Emma",
        "Liam", "Aria", "Noah", "Mina", "Gabriel", " Yasmin".strip(), "Victor",
        "arina".capitalize(), "Henrik", "Sora", "Dimitri", "Amina", "Rafael",
        "Ingrid", "Kieran", "Leila", "Malik", "Bianca", "Caleb", "Daria",
        "Emilio", "Farah", "Gideon", "Helena", "Idris", "Jolene", "Kasper", "Lydia",
    ]
    intros = [
        ("Hi! My name is {name}.", "Hello {name}! Nice to meet you."),
        ("Hello, I'm {name}.", "Hi {name}! Great to chat with you."),
        ("My name is {name}!", "Nice to meet you, {name}! How can I help?"),
        ("Please call me {name}.", "Sure thing, {name}! What can I do for you?"),
    ]
    asks = [
        ("What is my name?", "Your name is {name}."),
        ("What is my name?", "Your name is {name}."),
        ("Do you remember my name?", "Yes, your name is {name}!"),
        ("Who am I?", "You told me your name is {name}."),
    ]
    for i, name in enumerate(names):
        u1, a1 = intros[i % len(intros)]
        u2, a2 = asks[i % len(asks)]
        add(
            u2.format(name=name),
            a2.format(name=name),
            "multiturn",
            history=[
                {"role": "user", "content": u1.format(name=name)},
                {"role": "assistant", "content": a1.format(name=name)},
            ],
        )
        # Canonical "Hi! My name is X." -> "What is my name?" to sharpen exact span copying
        if i % 2 == 1:
            add(
                "What is my name?",
                f"Your name is {name}.",
                "multiturn",
                history=[
                    {"role": "user", "content": f"Hi! My name is {name}."},
                    {"role": "assistant", "content": f"Hello {name}! Nice to meet you."},
                ],
            )

    # 2) Preference / favorite-thing memory
    favorites = [
        ("color", "blue"), ("color", "green"), ("color", "purple"), ("color", "teal"),
        ("food", "pizza"), ("food", "sushi"), ("food", "pasta"), ("food", "tacos"),
        ("animal", "cats"), ("animal", "dogs"), ("animal", "dolphins"), ("animal", "owls"),
        ("hobby", "chess"), ("hobby", "painting"), ("hobby", "soccer"), ("hobby", "coding"),
        ("city", "Paris"), ("city", "Tokyo"), ("city", "Cairo"), ("city", "London"),
    ]
    for i, (kind, val) in enumerate(favorites):
        if kind == "city":
            u1, a1 = f"I live in {val}.", f"{val} sounds like a great city!"
            u2, a2 = "Where do I live?", f"You live in {val}."
        else:
            u1, a1 = f"My favorite {kind} is {val}.", f"Nice choice! {val.capitalize()} is wonderful."
            u2, a2 = f"What is my favorite {kind}?", f"Your favorite {kind} is {val}."
        add(
            u2, a2, "multiturn",
            history=[{"role": "user", "content": u1}, {"role": "assistant", "content": a1}],
        )

    # 3) 3-turn two-fact conversations (name + favorite item, querying either fact!)
    two_fact_cases = [
        ("Ibrahim", "coffee", "name"),
        ("Chloe", "strawberries", "item"),
        ("David", "basketball", "name"),
        ("Nora", "astronomy", "item"),
        ("Santiago", "guitars", "name"),
        ("Priya", "mangoes", "item"),
        ("Yuki", "origami", "name"),
        ("Fatima", "tea", "item"),
        ("Mateo", "cycling", "name"),
        ("Elena", "violins", "item"),
        ("Tariq", "chess", "name"),
        ("Sofia", "pancakes", "item"),
        ("Kenji", "ramen", "name"),
        ("Amira", "books", "item"),
    ]
    for name, item, ask_which in two_fact_cases:
        hist = [
            {"role": "user", "content": f"Hi, my name is {name}."},
            {"role": "assistant", "content": f"Hello {name}! Nice to meet you."},
            {"role": "user", "content": f"I really like {item}."},
            {"role": "assistant", "content": f"That's awesome, {name}! {item.capitalize()} is great."},
        ]
        if ask_which == "name":
            add("What is my name?", f"Your name is {name}.", "multiturn", history=hist)
        else:
            add("What do I like?", f"You like {item}.", "multiturn", history=hist)

    # 4) Multi-turn arithmetic follow-ups
    math_followups = [
        (4, 5, "+", 3, "+"),
        (10, 4, "-", 5, "+"),
        (6, 7, "+", 3, "-"),
        (3, 4, "*", 2, "+"),
        (8, 2, "+", 5, "+"),
        (15, 5, "-", 4, "+"),
        (5, 3, "*", 5, "-"),
        (9, 6, "+", 4, "-"),
        (7, 8, "+", 2, "+"),
        (12, 4, "-", 3, "*"),
    ]
    for a, b, op1, c, op2 in math_followups:
        r1 = a + b if op1 == "+" else (a - b if op1 == "-" else a * b)
        u1 = f"What is {a} {op1} {b}?"
        a1 = f"{a} {op1} {b} = {r1}."
        if op2 == "+":
            u2, a2 = f"Now add {c} to that.", f"{r1} + {c} = {r1 + c}."
        elif op2 == "-":
            u2, a2 = f"Now subtract {c} from that.", f"{r1} - {c} = {r1 - c}."
        else:
            u2, a2 = f"Now multiply that by {c}.", f"{r1} * {c} = {r1 * c}."
        add(u2, a2, "multiturn", history=[{"role": "user", "content": u1}, {"role": "assistant", "content": a1}])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stories", default=None, help="TinyStories text file (auto-detects train or valid)")
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--stories-count", type=int, default=220)
    parser.add_argument("--seed", type=int, default=1337, help="seed for building the example set")
    parser.add_argument("--shuffle-seed", type=int, default=7, help="seed for shuffling the unique rows")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    examples.clear()
    _seen_keys.clear()

    for prompts, answers in PERSONA:
        for i, p in enumerate(prompts):
            add(p, answers[i % len(answers)], "persona")
    build_math(rng)
    build_general(rng)
    build_stories(rng, resolve_stories_path(args.stories), args.stories_count)
    build_multiturn(rng)

    random.Random(args.shuffle_seed).shuffle(examples)

    counts: dict[str, int] = {}
    expanded_total = 0
    for ex in examples:
        counts[ex["source"]] = counts.get(ex["source"], 0) + 1
        expanded_total += int(ex.get("repeat", 1))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        for row in examples:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(
        f"Wrote {len(examples)} unique chat examples "
        f"(~{expanded_total} effective train rows with upsampling) to {out}"
    )
    print("  by source (unique): " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    print("  train repeats: " + ", ".join(f"{k}x{v}" for k, v in sorted(REPEAT.items())))


if __name__ == "__main__":
    main()
