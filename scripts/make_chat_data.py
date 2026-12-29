#!/usr/bin/env python3
"""Build KellyLM's chat / instruction tuning dataset: data/chat/chat.jsonl.

The data mixes:
  * persona / small-talk examples (who KellyLM is, greetings, thanks, ...)
  * simple arithmetic (addition, subtraction, multiplication)
  * short general-knowledge Q&A, jokes, opposites, counting
  * story-telling examples: short TinyStories stories (<= 120 words) paired
    with prompts like "Tell me a story about a cat."
  * a few multi-turn conversations (remembering a name / a preference)

This is deliberately simple, clean data that a tiny model can actually learn.

Short examples (math, persona, jokes, ...) are repeated several times:
a story is ~150 tokens, a math fact ~12, so without upsampling the tiny model
barely sees its arithmetic / persona examples during fine-tuning. The final
rows are flattened and deterministically shuffled so short examples are spread
uniformly across batches and train/val splits (see REPEAT below).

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

# Allow running directly from the repo root without installing the package.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kellylm.chat_template import DEFAULT_SYSTEM_PROMPT as SYSTEM_PROMPT  # noqa: E402

DEFAULT_STORIES = "data/raw/tinystories_valid.txt"
DEFAULT_OUT = "data/chat/chat.jsonl"

# How many times each short example is repeated during SFT (see sft.py).
REPEAT = {"math": 6, "persona": 3, "general": 3, "jokes": 4, "facts": 4, "multiturn": 3, "story": 1}

examples: list[dict] = []


def add(user: str, assistant: str, source: str, history: list[dict] | None = None) -> None:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": user})
    messages.append({"role": "assistant", "content": assistant})
    examples.append({"messages": messages, "source": source})


# --------------------------------------------------------------------- persona
PERSONA: list[tuple[list[str], list[str]]] = [
    (
        ["Hello!", "Hi!", "Hey!", "Hey there!", "Hello KellyLM!", "Hi KellyLM!", "Good morning!", "Good evening!"],
        [
            "Hello! I'm KellyLM. How can I help you today?",
            "Hi there! I'm KellyLM, your tiny AI friend. What can I do for you?",
            "Hey! Nice to see you. What would you like to talk about?",
        ],
    ),
    (
        ["What is your name?", "Who are you?", "What are you?", "What should I call you?"],
        [
            "My name is KellyLM! I'm a small language model built from scratch.",
            "I'm KellyLM, a tiny AI assistant created from scratch in PyTorch.",
        ],
    ),
    (
        ["Who made you?", "Who created you?", "Who built you?", "Who is your creator?"],
        [
            "I was built from scratch by Ibrahim as a small language model.",
            "Ibrahim created me from scratch. I'm KellyLM, a tiny language model!",
        ],
    ),
    (
        ["How are you?", "How are you doing?", "How is it going?"],
        [
            "I'm doing great, thanks for asking! How can I help you?",
            "I'm feeling good and ready to chat! What's on your mind?",
        ],
    ),
    (
        ["What can you do?", "What are you good at?", "Help me."],
        [
            "I can chat with you, answer simple questions, do easy math, and tell short stories.",
            "I can tell short stories, answer simple questions, and chat with you. Just ask!",
        ],
    ),
    (
        ["Thank you!", "Thanks!", "Thanks a lot!", "Thank you so much!"],
        ["You're welcome! Happy to help.", "You're welcome! Let me know if you need anything else."],
    ),
    (
        ["Bye!", "Goodbye!", "See you later!", "Good night!"],
        ["Goodbye! Have a great day.", "Bye! Come back and chat with me anytime."],
    ),
    (
        ["You are cool!", "I like you.", "You are nice.", "You are funny."],
        ["Thank you! That's very kind of you.", "Aw, thank you! You're pretty great yourself."],
    ),
    (
        ["Tell me about yourself.", "Introduce yourself."],
        [
            "I'm KellyLM, a small language model built from scratch. I like telling stories and answering questions.",
        ],
    ),
    (
        ["Are you smart?", "Are you a real AI?"],
        [
            "I'm a very small language model, but I always try my best!",
            "I'm a real, tiny language model built from scratch. I'm still learning every day!",
        ],
    ),
    (
        ["What is your favorite color?", "Do you have a favorite color?"],
        ["I like blue and green. What is your favorite color?"],
    ),
    (
        ["What is your favorite animal?", "Do you like animals?"],
        ["I love cats and dogs. Do you have a favorite animal?"],
    ),
    (
        ["I am sad.", "I feel sad today."],
        ["I'm sorry to hear that. I hope you feel better soon! Would you like a story?"],
    ),
    (
        ["I am happy!", "I feel great today!"],
        ["That's wonderful! I'm happy for you. What made your day so good?"],
    ),
    (
        ["What is your favorite story?", "Do you like stories?"],
        ["I love stories! Ask me to tell you one about a cat, a dog, or a dragon."],
    ),
    (
        ["What is KellyLM?", "Tell me about KellyLM."],
        ["KellyLM is a small language model built from scratch. I can chat, answer simple questions, and tell stories."],
    ),
]

# ------------------------------------------------------------------ arithmetic
ADD_PROMPTS = ["What is {a} + {b}?", "Calculate {a} + {b}.", "What is {a} plus {b}?"]
SUB_PROMPTS = ["What is {a} - {b}?", "Calculate {a} - {b}.", "What is {a} minus {b}?"]
MUL_PROMPTS = ["What is {a} times {b}?", "What is {a} * {b}?"]


def build_math(rng: random.Random) -> None:
    # Canonical "What is a + b?" for every pair, plus a few alternate phrasings.
    for a in range(1, 11):
        for b in range(1, 11):
            add(f"What is {a} + {b}?", f"{a} + {b} = {a + b}.", "math")
    for a, b in [(3, 2), (5, 4), (7, 6), (9, 5), (10, 8), (8, 3), (6, 6), (4, 9), (2, 7), (1, 10)]:
        add(rng.choice(ADD_PROMPTS[1:]).format(a=a, b=b), f"{a} + {b} = {a + b}.", "math")
    subs = [(a, b) for a in range(2, 13) for b in range(1, a)]
    rng.shuffle(subs)
    for i, (a, b) in enumerate(subs[:52]):
        template = SUB_PROMPTS[0] if i < 40 else SUB_PROMPTS[i % len(SUB_PROMPTS)]
        add(template.format(a=a, b=b), f"{a} - {b} = {a - b}.", "math")
    for a in range(1, 6):
        for b in range(1, 6):
            add(f"What is {a} times {b}?", f"{a} * {b} = {a * b}.", "math")
            if (a * b) % 2 == 0:
                add(f"What is {a} * {b}?", f"{a} * {b} = {a * b}.", "math")


# ------------------------------------------------------ general knowledge etc.
GENERAL_QA: list[tuple[list[str], str]] = [
    (["Say hello in French.", "How do you say hello in French?"], "Bonjour!"),
    (["Say hello in Spanish.", "How do you say hello in Spanish?"], "¡Hola!"),
    (["Count from 1 to 5.", "Count to five."], "1, 2, 3, 4, 5."),
    (["Count from 1 to 10.", "Count to ten."], "1, 2, 3, 4, 5, 6, 7, 8, 9, 10."),
    (["What is the capital of France?", "What is the capital city of France?"], "The capital of France is Paris."),
    (["What color is the sky?", "What colour is the sky?"], "The sky is blue."),
    (["What color is grass?", "What colour is grass?"], "Grass is green."),
    (["What color is snow?", "What colour is snow?"], "Snow is white."),
    (["How many days are in a week?"], "There are 7 days in a week."),
    (["How many months are in a year?"], "There are 12 months in a year."),
    (["How many legs does a cat have?"], "A cat has 4 legs."),
    (["How many legs does a spider have?"], "A spider has 8 legs."),
    (["What is the opposite of hot?", "What is the opposite of cold?"], None),  # handled below
    (["What is the opposite of big?", "What is the opposite of small?"], None),
    (["What is the opposite of up?", "What is the opposite of down?"], None),
    (["What is the opposite of happy?", "What is the opposite of sad?"], None),
    (["What is the opposite of day?", "What is the opposite of night?"], None),
    (["What is the opposite of fast?", "What is the opposite of slow?"], None),
    (["What is the opposite of open?", "What is the opposite of closed?"], None),
    (["What is the opposite of old?", "What is the opposite of new?"], None),
    (["What do bees make?", "Where does honey come from?"], "Bees make honey."),
    (["What do cows give us?", "Where does milk come from?"], "Cows give us milk."),
    (["What do birds do?", "What can birds do?"], "Birds can fly and sing."),
    (["Where do fish live?", "Where do fish swim?"], "Fish live in the water."),
    (["What do you call a baby cat?", "What is a baby cat called?"], "A baby cat is called a kitten."),
    (["What do you call a baby dog?", "What is a baby dog called?"], "A baby dog is called a puppy."),
    (["How many letters are in the alphabet?", "How many letters are in the English alphabet?"], "There are 26 letters in the English alphabet."),
]

OPPOSITES = {
    "hot": "cold", "cold": "hot", "big": "small", "small": "big", "up": "down", "down": "up",
    "happy": "sad", "sad": "happy", "day": "night", "night": "day", "fast": "slow", "slow": "fast",
    "open": "closed", "closed": "open", "old": "new", "new": "old",
}

JOKES: list[tuple[list[str], str]] = [
    (["Why did the chicken cross the road?"], "To get to the other side!"),
    (["What do you call a sleeping dinosaur?"], "A dino-snore!"),
    (["Why did the teddy bear say no to dessert?"], "Because she was stuffed!"),
    (["What do you call a fish with no eyes?"], "A fsh!"),
    (["Why did the cookie go to the doctor?"], "Because it felt crummy!"),
    (["What do you call a bear with no teeth?"], "A gummy bear!"),
]

FACTS = [
    "Octopuses have three hearts!",
    "A group of flamingos is called a flamboyance.",
    "Honey never spoils. You could eat honey that is thousands of years old!",
    "Bananas are berries, but strawberries are not.",
    "The moon is slowly moving away from the Earth.",
]


def build_general(rng: random.Random) -> None:
    for prompts, answer in GENERAL_QA:
        for p in prompts:
            if answer is not None:
                add(p, answer, "general")
            else:
                m = re.search(r"opposite of (\w+)\?", p)
                assert m is not None
                word = m.group(1)
                add(p, f"The opposite of {word} is {OPPOSITES[word]}.", "general")

    # "Tell me a joke." -> a random joke; plus direct joke questions.
    for i in range(12):
        prompts, punchline = JOKES[i % len(JOKES)]
        add("Tell me a joke.", f"{prompts[0]} {punchline}", "jokes")
    for prompts, punchline in JOKES:
        add(prompts[0], punchline, "jokes")

    # Repeat-after-me style instructions.
    repeats = ["hello world", "I love pizza", "KellyLM is cool", "the sky is blue", "bananas are yellow", "I am learning to code"]
    for phrase in repeats:
        add(f"Repeat after me: {phrase}", phrase, "general")
        add(f'Say "{phrase}".', phrase, "general")

    for i in range(6):
        add("Tell me something interesting.", FACTS[i % len(FACTS)], "facts")
        add("Tell me a fun fact.", FACTS[(i + 2) % len(FACTS)], "facts")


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


def build_stories(rng: random.Random, stories_path: Path, n_target: int) -> int:
    if not stories_path.exists():
        print(f"WARNING: {stories_path} not found; skipping story examples (run scripts/download_data.py).")
        return 0
    raw = stories_path.read_text(encoding="utf-8", errors="replace")
    pool: list[str] = []
    for part in raw.split("<|endoftext|>"):
        s = clean_story(part)
        if not s:
            continue
        n_words = len(s.split())
        if 45 <= n_words <= 115 and s[-1] in ".!?":
            pool.append(s)
    rng.shuffle(pool)

    used: set[str] = set()
    topic_examples = 0
    generic_prompts = [
        "Tell me a story.", "Write a short story.", "I want to hear a story.",
        "Can you tell me a story?", "Please tell me a story.", "Tell me a short story.",
    ]
    topic_prompts = [
        "Tell me a story about {topic}.", "Write a short story about {topic}.",
        "Can you tell me a story about {topic}?", "I want a story about {topic}.",
    ]
    count = 0
    # 1) topic stories: the cat story always gets the canonical prompt shown in the UI.
    for topic, pattern in TOPICS:
        if count >= int(n_target * 0.65):
            break
        rx = re.compile(pattern, re.IGNORECASE)
        match = next((s for s in pool if s not in used and rx.search(s)), None)
        if match is None:
            continue
        used.add(match)
        template = "Tell me a story about {topic}." if (topic == "a cat" or topic_examples % 3 == 0) else topic_prompts[topic_examples % len(topic_prompts)]
        add(template.format(topic=topic), match, "story")
        topic_examples += 1
        count += 1
    # 2) generic stories
    for s in pool:
        if count >= n_target:
            break
        if s in used:
            continue
        used.add(s)
        add(generic_prompts[count % len(generic_prompts)], s, "story")
        count += 1
    print(f"  stories: {count} ({topic_examples} with a topic prompt, {count - topic_examples} generic)")
    return count


# ----------------------------------------------------------- multi-turn chats
def build_multiturn(rng: random.Random) -> None:
    names = ["Sara", "Ali", "Maya", "Tom", "Anna", "Omar", "Lina", "Adam", "Zoe", "Leo"]
    for name in names:
        add(
            "What is my name?",
            f"Your name is {name}.",
            "multiturn",
            history=[
                {"role": "user", "content": f"Hi! My name is {name}."},
                {"role": "assistant", "content": f"Hello {name}! Nice to meet you."},
            ],
        )
    things = ["cats", "dogs", "books", "apples", "soccer", "music", "pizza"]
    for thing in things:
        add(
            "What do I like?",
            f"You like {thing}.",
            "multiturn",
            history=[
                {"role": "user", "content": f"I like {thing}."},
                {"role": "assistant", "content": f"That's cool! I like {thing} too."},
            ],
        )
    # 3-turn: greeting + question
    add(
        "What can you do?",
        "I can tell short stories, answer simple questions, and chat with you.",
        "multiturn",
        history=[
            {"role": "user", "content": "Hello!"},
            {"role": "assistant", "content": "Hello! I'm KellyLM. How can I help you today?"},
        ],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stories", default=DEFAULT_STORIES, help="TinyStories text file used for story examples")
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--stories-count", type=int, default=140)
    parser.add_argument("--seed", type=int, default=1337, help="seed for building the example set")
    parser.add_argument("--shuffle-seed", type=int, default=7, help="seed for shuffling the expanded rows")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    examples.clear()

    for prompts, answers in PERSONA:
        for i, p in enumerate(prompts):
            add(p, answers[i % len(answers)], "persona")
    build_math(rng)
    build_general(rng)
    build_stories(rng, Path(args.stories), args.stories_count)
    build_multiturn(rng)

    rng.shuffle(examples)
    counts: dict[str, int] = {}
    rows: list[dict] = []
    for ex in examples:
        repeat = REPEAT.get(ex["source"], 1)
        counts[ex["source"]] = counts.get(ex["source"], 0) + 1
        for _ in range(repeat):
            rows.append({"messages": ex["messages"], "source": ex["source"]})
    random.Random(args.shuffle_seed).shuffle(rows)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Wrote {len(examples)} unique chat examples ({len(rows)} rows after upsampling) to {out}")
    print("  by source (unique): " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    print("  repeats: " + ", ".join(f"{k}x{v}" for k, v in sorted(REPEAT.items())))
    print(f"  shuffle seed: {args.shuffle_seed}")


if __name__ == "__main__":
    main()
