"""Curated semantic word bank and dictionary loader for the Word Guessing Game."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Set, Tuple

# Curated secret-word pool organized by (category, difficulty).
# Every word is a recognizable, single English word chosen for rich semantic
# associations so players can reason their way from cold to hot.
WORD_BANK: Dict[str, Dict[str, Tuple[str, ...]]] = {
    "Nature & Weather": {
        "easy": (
            "ocean", "mountain", "river", "forest", "desert", "island", "volcano",
            "waterfall", "rain", "snow", "thunder", "lightning", "rainbow", "cloud",
            "wind", "storm", "sunrise", "sunset", "moon", "star", "earth", "sand",
            "stone", "grass", "flower", "tree", "leaf", "garden", "beach", "wave",
            "lake", "valley", "canyon", "meadow", "jungle", "cave", "ice", "frost",
            "fog", "breeze", "shadow", "flame", "smoke", "soil", "mud", "pond",
        ),
        "medium": (
            "glacier", "avalanche", "horizon", "eclipse", "aurora", "tsunami",
            "hurricane", "tornado", "monsoon", "drought", "blizzard", "tide",
            "coral", "reef", "marsh", "swamp", "prairie", "tundra", "oasis",
            "plateau", "ridge", "summit", "crater", "geyser", "lagoon", "fjord",
            "delta", "estuary", "canopy", "moss", "fern", "pollen", "nectar",
            "amber", "quartz", "crystal", "pebble", "boulder", "cliff", "dune",
            "mist", "dew", "hail", "gale", "cyclone", "wildfire",
        ),
        "hard": (
            "solstice", "equinox", "zenith", "permafrost", "archipelago", "peninsula",
            "caldera", "stalactite", "bioluminescence", "mirage", "monolith",
            "watershed", "stratum", "erosion", "sediment", "magma", "tectonic",
            "barometer", "stratosphere", "cirrus", "cumulus", "zephyr", "tempest",
            "deluge", "chasm", "abyss", "gorge", "steppe", "savanna", "sequoia",
        ),
    },
    "Animals & Wildlife": {
        "easy": (
            "dog", "cat", "lion", "tiger", "bear", "wolf", "fox", "deer",
            "elephant", "giraffe", "zebra", "monkey", "rabbit", "mouse", "horse",
            "cow", "sheep", "pig", "chicken", "duck", "eagle", "owl", "penguin",
            "dolphin", "whale", "shark", "octopus", "turtle", "frog", "snake",
            "butterfly", "bee", "ant", "spider", "fish", "crab", "lobster", "seal",
            "camel", "panda", "koala", "kangaroo", "parrot", "swan", "crow", "bat",
        ),
        "medium": (
            "cheetah", "leopard", "panther", "jaguar", "hyena", "hippo", "rhino",
            "gorilla", "chimpanzee", "orangutan", "sloth", "raccoon", "badger",
            "otter", "beaver", "hedgehog", "squirrel", "porcupine", "flamingo",
            "pelican", "peacock", "falcon", "hawk", "raven", "hummingbird",
            "woodpecker", "sparrow", "salmon", "trout", "jellyfish", "starfish",
            "seahorse", "squid", "stingray", "crocodile", "alligator", "lizard",
            "chameleon", "iguana", "scorpion", "dragonfly", "firefly", "beetle",
        ),
        "hard": (
            "platypus", "narwhal", "axolotl", "pangolin", "armadillo", "capybara",
            "meerkat", "lemur", "gazelle", "antelope", "bison", "walrus",
            "manatee", "beluga", "orca", "albatross", "kingfisher", "vulture",
            "ostrich", "emu", "kiwi", "gecko", "salamander", "tarantula",
            "cicada", "mantis", "moth", "caterpillar", "chrysalis", "peregrine",
        ),
    },
    "Food & Drink": {
        "easy": (
            "bread", "butter", "cheese", "milk", "egg", "rice", "pasta", "pizza",
            "burger", "sandwich", "soup", "salad", "steak", "chicken", "bacon",
            "apple", "banana", "orange", "grape", "strawberry", "lemon", "peach",
            "mango", "melon", "cherry", "tomato", "potato", "onion", "garlic",
            "carrot", "corn", "pepper", "salt", "sugar", "honey", "chocolate",
            "cake", "cookie", "donut", "pie", "coffee", "tea", "juice", "water",
            "soda", "wine", "beer", "cream", "yogurt", "cereal",
        ),
        "medium": (
            "espresso", "latte", "cappuccino", "smoothie", "lemonade", "cocoa",
            "croissant", "bagel", "muffin", "pancake", "waffle", "omelet",
            "lasagna", "risotto", "sushi", "ramen", "noodle", "dumpling",
            "taco", "burrito", "nachos", "curry", "kebab", "paella",
            "avocado", "broccoli", "spinach", "mushroom", "olive", "cucumber",
            "pineapple", "watermelon", "blueberry", "raspberry", "coconut",
            "almond", "walnut", "peanut", "cinnamon", "vanilla", "ginger",
            "basil", "mustard", "vinegar", "caramel", "brownie", "pudding",
        ),
        "hard": (
            "saffron", "turmeric", "cardamom", "nutmeg", "rosemary", "thyme",
            "oregano", "coriander", "paprika", "wasabi", "tahini", "hummus",
            "falafel", "gnocchi", "ravioli", "tiramisu", "souffle", "macaron",
            "baklava", "pretzel", "biscotti", "sourdough", "brioche", "focaccia",
            "artichoke", "asparagus", "eggplant", "pomegranate", "fig", "pistachio",
            "hazelnut", "truffle", "caviar", "fermentation", "barista", "sommelier",
        ),
    },
    "Home & Everyday": {
        "easy": (
            "house", "room", "door", "window", "wall", "floor", "roof", "stairs",
            "kitchen", "bedroom", "bathroom", "table", "chair", "sofa", "bed",
            "pillow", "blanket", "lamp", "mirror", "clock", "key", "lock",
            "cup", "mug", "plate", "bowl", "spoon", "fork", "knife", "pan",
            "pot", "oven", "fridge", "sink", "soap", "towel", "brush", "comb",
            "shirt", "pants", "shoes", "hat", "coat", "jacket", "glasses", "watch",
            "bag", "wallet", "umbrella", "candle", "box", "book", "pen", "paper",
        ),
        "medium": (
            "balcony", "chimney", "basement", "attic", "hallway", "porch", "garage",
            "curtain", "carpet", "cushion", "mattress", "wardrobe", "cabinet",
            "shelf", "drawer", "bookshelf", "fireplace", "chandelier", "lantern",
            "toaster", "blender", "kettle", "microwave", "dishwasher", "vacuum",
            "broom", "mop", "bucket", "laundry", "hanger", "zipper", "button",
            "pocket", "scarf", "gloves", "boots", "sneakers", "sweater", "backpack",
            "suitcase", "luggage", "passport", "envelope", "stamp", "calendar",
            "notebook", "scissors", "tape", "glue", "hammer", "wrench",
        ),
        "hard": (
            "threshold", "banister", "skylight", "pantry", "foyer", "hearth",
            "tapestry", "ottoman", "armoire", "heirloom", "porcelain", "ceramic",
            "crystal", "cutlery", "colander", "spatula", "whisk", "thermos",
            "pendulum", "hourglass", "sundial", "padlock", "compass", "binoculars",
            "typewriter", "quill", "parchment", "bookmark", "briefcase", "satchel",
        ),
    },
    "Science & Technology": {
        "easy": (
            "computer", "phone", "screen", "keyboard", "mouse", "internet", "email",
            "website", "camera", "video", "radio", "television", "battery", "cable",
            "robot", "rocket", "planet", "space", "galaxy", "sun", "gravity",
            "energy", "power", "light", "heat", "magnet", "atom", "cell",
            "brain", "heart", "blood", "bone", "muscle", "medicine", "doctor",
            "hospital", "lab", "science", "math", "number", "code", "data",
            "network", "server", "software", "hardware", "engine", "wheel", "gear",
        ),
        "medium": (
            "algorithm", "database", "encryption", "firewall", "browser", "search",
            "satellite", "telescope", "microscope", "laser", "sensor", "circuit",
            "microchip", "processor", "memory", "bandwidth", "cloud", "virtual",
            "simulation", "quantum", "electron", "proton", "neutron", "molecule",
            "element", "oxygen", "carbon", "hydrogen", "nitrogen", "helium",
            "radiation", "spectrum", "prism", "velocity", "friction", "momentum",
            "voltage", "current", "frequency", "wavelength", "orbit", "comet",
            "asteroid", "nebula", "cosmos", "genome", "vaccine", "bacteria",
        ),
        "hard": (
            "entropy", "catalyst", "isotope", "photon", "supernova", "singularity",
            "relativity", "thermodynamics", "electromagnetism", "semiconductor",
            "transistor", "protocol", "latency", "compiler", "recursion", "heuristic",
            "topology", "calculus", "logarithm", "theorem", "axiom", "hypothesis",
            "osmosis", "photosynthesis", "mitochondria", "synapse", "neuron",
            "cybernetics", "telemetry", "cryogenics", "nanotechnology", "paradox",
        ),
    },
    "Travel & Places": {
        "easy": (
            "city", "town", "village", "country", "street", "road", "bridge",
            "highway", "airport", "station", "train", "bus", "car", "taxi",
            "truck", "bike", "bicycle", "boat", "ship", "plane", "airplane",
            "hotel", "school", "library", "museum", "park", "zoo", "bank",
            "store", "market", "mall", "restaurant", "cafe", "bakery", "cinema",
            "theater", "stadium", "church", "temple", "castle", "palace", "farm",
            "office", "factory", "harbor", "port", "map", "ticket", "tower",
        ),
        "medium": (
            "metropolis", "suburb", "boulevard", "avenue", "alley", "plaza",
            "fountain", "monument", "statue", "cathedral", "mosque", "shrine",
            "fortress", "citadel", "lighthouse", "pier", "dock", "marina",
            "ferry", "subway", "tram", "scooter", "motorcycle", "helicopter",
            "submarine", "yacht", "sailboat", "canoe", "kayak", "runway",
            "terminal", "customs", "embassy", "border", "frontier", "compass",
            "itinerary", "resort", "hostel", "campsite", "trail", "summit",
            "aquarium", "observatory", "planetarium", "gallery", "arcade",
        ),
        "hard": (
            "labyrinth", "sanctuary", "acropolis", "amphitheater", "colosseum",
            "aqueduct", "viaduct", "catacomb", "monastery", "pagoda", "bazaar",
            "promenade", "esplanade", "crossroads", "wayfarer", "expedition",
            "odyssey", "pilgrimage", "sojourn", "excursion", "caravan", "gondola",
            "funicular", "turnpike", "meridian", "longitude", "latitude", "cartography",
        ),
    },
    "Arts & Entertainment": {
        "easy": (
            "music", "song", "dance", "art", "paint", "drawing", "sketch",
            "color", "picture", "photo", "movie", "film", "story", "novel",
            "poem", "poetry", "game", "puzzle", "toy", "card", "dice", "chess",
            "guitar", "piano", "drum", "violin", "trumpet", "flute", "singer",
            "band", "concert", "stage", "actor", "magic", "circus", "comedy",
            "drama", "magic", "cartoon", "comic", "poster", "crown", "ring",
        ),
        "medium": (
            "symphony", "orchestra", "melody", "harmony", "rhythm", "tempo",
            "chorus", "lyric", "ballad", "opera", "jazz", "blues", "acoustic",
            "saxophone", "cello", "harp", "accordion", "sculpture", "portrait",
            "landscape", "canvas", "easel", "palette", "mosaic", "origami",
            "pottery", "calligraphy", "typography", "cinema", "director",
            "screenplay", "script", "costume", "makeup", "spotlight", "curtain",
            "encore", "applause", "festival", "carnival", "riddle", "trivia",
        ),
        "hard": (
            "sonata", "concerto", "crescendo", "staccato", "overture", "libretto",
            "fresco", "chiaroscuro", "surrealism", "impressionism", "minimalism",
            "vignette", "silhouette", "collage", "caricature", "satire", "allegory",
            "metaphor", "sonnet", "haiku", "prologue", "epilogue", "anthology",
            "protagonist", "archetype", "catharsis", "choreography", "improvisation",
            "virtuoso", "maestro", "renaissance", "baroque",
        ),
    },
    "Sports & Games": {
        "easy": (
            "soccer", "football", "basketball", "baseball", "tennis", "golf",
            "hockey", "swimming", "running", "cycling", "boxing", "skiing",
            "skating", "surfing", "climbing", "fishing", "camping", "hiking",
            "ball", "goal", "score", "team", "player", "coach", "referee",
            "winner", "champion", "trophy", "medal", "prize", "race", "match",
            "stadium", "field", "court", "track", "pool", "gym", "yoga",
        ),
        "medium": (
            "marathon", "sprint", "relay", "hurdle", "javelin", "archery",
            "fencing", "wrestling", "karate", "judo", "gymnastics", "diving",
            "rowing", "sailing", "bowling", "billiards", "badminton", "squash",
            "volleyball", "rugby", "cricket", "snowboard", "skateboard", "parkour",
            "tournament", "playoff", "championship", "league", "quarterback",
            "goalkeeper", "striker", "pitcher", "catcher", "racket", "helmet",
            "jersey", "whistle", "scoreboard", "overtime", "penalty", "tactic",
        ),
        "hard": (
            "triathlon", "decathlon", "pentathlon", "biathlon", "velodrome",
            "regatta", "equestrian", "dressage", "polo", "curling", "lacrosse",
            "squash", "checkmate", "stalemate", "gambit", "endgame", "backgammon",
            "domino", "solitaire", "crossword", "sudoku", "olympiad", "podium",
            "underdog", "comeback", "sportsmanship", "stamina", "agility", "endurance",
        ),
    },
    "Emotions & Mind": {
        "easy": (
            "love", "joy", "happy", "smile", "laugh", "hope", "peace", "calm",
            "kind", "trust", "dream", "wish", "friend", "family", "pride",
            "fear", "anger", "sad", "cry", "worry", "stress", "shock",
            "surprise", "luck", "truth", "idea", "thought", "mind", "memory",
            "focus", "sleep", "awake", "courage", "brave", "honor", "respect",
            "grace", "charm", "humor", "fun", "freedom", "justice", "wisdom",
        ),
        "medium": (
            "nostalgia", "curiosity", "wonder", "gratitude", "compassion", "empathy",
            "sympathy", "affection", "devotion", "passion", "enthusiasm", "relief",
            "serenity", "harmony", "confidence", "ambition", "patience", "humility",
            "envy", "jealousy", "regret", "guilt", "shame", "sorrow", "grief",
            "loneliness", "anxiety", "panic", "doubt", "confusion", "boredom",
            "intuition", "imagination", "creativity", "insight", "clarity", "logic",
            "reason", "belief", "faith", "destiny", "fortune", "mystery", "secret",
        ),
        "hard": (
            "serendipity", "epiphany", "euphoria", "melancholy", "solitude",
            "resilience", "perseverance", "fortitude", "altruism", "integrity",
            "authenticity", "vulnerability", "ambivalence", "apathy", "ennui",
            "catharsis", "reverie", "whimsy", "zen", "mindfulness", "empathy",
            "cognition", "perception", "subconscious", "ephemeral", "ineffable",
            "wanderlust", "sonder", "lucidity", "equanimity", "stoicism", "hubris",
        ),
    },
    "Society & Professions": {
        "easy": (
            "teacher", "student", "nurse", "pilot", "chef", "baker", "farmer",
            "artist", "writer", "singer", "driver", "police", "firefighter",
            "soldier", "judge", "lawyer", "king", "queen", "prince", "hero",
            "leader", "captain", "worker", "builder", "painter", "tailor",
            "money", "coin", "price", "shop", "trade", "work", "job",
            "school", "college", "class", "exam", "grade", "award", "gift",
            "party", "wedding", "holiday", "festival", "news", "letter", "flag",
        ),
        "medium": (
            "architect", "engineer", "scientist", "surgeon", "detective", "journalist",
            "photographer", "musician", "sculptor", "librarian", "astronomer",
            "biologist", "chemist", "historian", "philosopher", "economist",
            "diplomat", "ambassador", "mayor", "senator", "governor", "monarch",
            "knight", "guardian", "explorer", "pioneer", "inventor", "merchant",
            "artisan", "carpenter", "blacksmith", "potter", "weaver", "jeweler",
            "economy", "currency", "budget", "treasure", "fortune", "legacy",
            "tradition", "culture", "heritage", "ceremony", "ritual", "democracy",
        ),
        "hard": (
            "cartographer", "archaeologist", "anthropologist", "cryptographer",
            "alchemist", "apothecary", "chronicler", "archivist", "curator",
            "philanthropist", "entrepreneur", "visionary", "mentor", "apprentice",
            "guild", "syndicate", "sovereignty", "diplomacy", "constitution",
            "republic", "utopia", "renaissance", "enlightenment", "paradigm",
            "chronicle", "manuscript", "covenant", "meritocracy", "stewardship",
        ),
    },
}


def get_vocab_entries(
    difficulty: str = "all",
    category: str = "all",
) -> List[Tuple[str, str, str]]:
    """Return unique (word, category, difficulty) entries filtered by criteria."""
    seen: Set[str] = set()
    entries: List[Tuple[str, str, str]] = []
    diff_filter = difficulty.lower()
    cat_filter = category.lower()

    for cat_name, tiers in WORD_BANK.items():
        if cat_filter != "all" and cat_name.lower() != cat_filter:
            continue
        for tier_name, words in tiers.items():
            if diff_filter != "all" and tier_name.lower() != diff_filter:
                continue
            for raw_word in words:
                w = raw_word.strip().lower()
                if w and w.isalpha() and w not in seen:
                    seen.add(w)
                    entries.append((w, cat_name, tier_name))
    return entries


def get_all_curated_words() -> List[str]:
    """Return the deduplicated list of all curated words in deterministic order."""
    return [word for word, _, _ in get_vocab_entries()]


def get_word_metadata(word: str) -> Tuple[str, str]:
    """Return (category, difficulty) for a curated word, or ('General', 'custom')."""
    target = word.strip().lower()
    for cat_name, tiers in WORD_BANK.items():
        for tier_name, words in tiers.items():
            if target in words:
                return cat_name, tier_name
    return "General", "custom"


def get_categories() -> List[str]:
    """Return sorted list of available word categories."""
    return list(WORD_BANK.keys())


def load_dictionary(path: str | Path = "words.txt") -> Set[str]:
    """Load the full dictionary set used to validate player guesses."""
    words_path = Path(path)
    valid_words: Set[str] = set(get_all_curated_words())
    if words_path.exists():
        with words_path.open("r", encoding="utf-8") as f:
            for line in f:
                w = line.strip().lower()
                if w and w.isalpha():
                    valid_words.add(w)
    return valid_words
