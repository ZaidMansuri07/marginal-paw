"""Step 27: collect free-licence practice pictures for the photo checks (training only; never shipped or committed).
Classes (folder data/extra/<class>/):
  fake_pet      drawings, paintings, cartoons, anime, sculptures, toys of cats and dogs (Wikimedia Commons + Openverse)
  ai_pet        AI-generated cats and dogs uploaded to Wikimedia Commons (many different generators)
  other_animal  photos of animals that are not cats or dogs (Openverse, category=photograph)
Only CC0 / public domain / CC BY / CC BY-SA files are kept; credits.csv records title, author, licence and source.
Polite: one request at a time, generic User-Agent, backs off on HTTP 429."""
import os, sys, json, time, csv, random, hashlib, urllib.request, urllib.parse, io
from PIL import Image

_MAIN = os.environ.get("MARGINAL_PAW_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = _MAIN + "/data/extra"
UA = {"User-Agent": "pet-image-dataset-builder/0.1 (python-urllib; training a small open-source image classifier)"}
OK_LIC = ("cc0", "public domain", "pd", "cc by", "cc-by", "cc by-sa", "cc-by-sa", "attribution", "pdm", "by", "by-sa")
BAD_LIC = ("nc", "nd", "fair use", "non-free", "copyrighted")
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)


def get(url, tries=5):
    for t in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=40) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (429, 503): time.sleep(10 * (t + 1)); continue
            if e.code == 404: return None
            time.sleep(3)
        except Exception:
            time.sleep(3)
    return None


def lic_ok(s):
    s = (s or "").lower()
    return s and not any(b in s for b in BAD_LIC) and any(s.startswith(o) or o in s for o in OK_LIC)


def commons_cat(cat, depth, cap, seen_cats):
    """Files (title, thumburl, licence, artist) in a Commons category, recursing into subcategories."""
    out, queue = [], [(cat, 0)]
    while queue and len(out) < cap:
        c, d = queue.pop(0)
        if c in seen_cats: continue
        seen_cats.add(c)
        cont = {}
        while len(out) < cap:
            q = {"action": "query", "format": "json", "generator": "categorymembers", "gcmtitle": "Category:" + c,
                 "gcmtype": "file|subcat", "gcmlimit": "200", "prop": "imageinfo", "iiprop": "url|extmetadata|mime",
                 "iiurlwidth": "500", **cont}
            raw = get("https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(q))
            if not raw: break
            j = json.loads(raw)
            for p in (j.get("query", {}).get("pages", {}) or {}).values():
                if p.get("ns") == 14:
                    if d + 1 <= depth: queue.append((p["title"].split(":", 1)[1], d + 1))
                    continue
                ii = (p.get("imageinfo") or [{}])[0]
                meta = ii.get("extmetadata", {})
                lic = meta.get("LicenseShortName", {}).get("value", "")
                if ii.get("thumburl") and lic_ok(lic) and ii.get("mime", "").startswith("image/"):
                    out.append(dict(title=p["title"], url=ii["thumburl"], license=lic, source=ii.get("descriptionurl", ""),
                                    author=meta.get("Artist", {}).get("value", "")[:120]))
            if "continue" not in j: break
            cont = j["continue"]; time.sleep(0.3)
    return out


def openverse(q, category, pages):
    out = []
    for page in range(1, pages + 1):
        u = "https://api.openverse.org/v1/images/?" + urllib.parse.urlencode(
            {"q": q, "category": category, "license": "cc0,pdm,by,by-sa", "page_size": 20, "page": page, "mature": "false"})
        raw = get(u)
        if not raw: break
        j = json.loads(raw)
        for r in j.get("results", []):
            out.append(dict(title=r.get("title", ""), url=r.get("thumbnail") or r.get("url"), license=f"{r.get('license')} {r.get('license_version') or ''}",
                            source=r.get("foreign_landing_url", ""), author=(r.get("creator") or "")[:120]))
        if page >= j.get("page_count", 0): break
        time.sleep(0.8)
    return out


def save(cls, items, limit):
    d = f"{OUT}/{cls}"; os.makedirs(d, exist_ok=True)
    have = {f for f in os.listdir(d)}
    done_src = set()  # same picture already saved under another thumbnail size: skip it (no duplicates)
    if os.path.exists(f"{OUT}/credits.csv"):
        done_src = {r[5] for r in csv.reader(open(f"{OUT}/credits.csv", encoding="utf-8")) if len(r) > 5 and r[0] == cls and r[5]}
    cred = open(f"{OUT}/credits.csv", "a", newline="", encoding="utf-8"); w = csv.writer(cred)
    n = len([f for f in have if f.endswith(".jpg")]); random.Random(0).shuffle(items)
    for it in items:
        if n >= limit: break
        name = hashlib.sha1(it["url"].encode()).hexdigest()[:16] + ".jpg"
        if name in have or not it["url"] or (it["source"] and it["source"] in done_src): continue
        raw = get(it["url"])
        if not raw: continue
        try:
            im = Image.open(io.BytesIO(raw))
            if im.mode in ("RGBA", "LA", "P"):
                im = im.convert("RGBA"); bg = Image.new("RGB", im.size, (255, 255, 255)); bg.paste(im, mask=im.split()[-1]); im = bg
            im = im.convert("RGB")
            if min(im.size) < 96: continue
            im.thumbnail((512, 512)); im.save(f"{d}/{name}", quality=90)
        except Exception:
            continue
        have.add(name); n += 1
        w.writerow([cls, name, it["title"], it["author"], it["license"], it["source"]]); cred.flush()
        time.sleep(0.15)
    cred.close(); return n


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    seen = set()
    what = sys.argv[1:] or ["ai_pet", "fake_pet", "other_animal"]
    if "ai_pet" in what:
        items = []
        for c in ["AI-generated cats", "AI-generated cat portraits", "AI-generated dogs", "AI-generated dog portraits",
                  "AI-generated images of cats", "AI-generated images of dogs", "AI-generated kittens", "AI-generated puppies"]:
            got = commons_cat(c, 2, 600, seen); log("commons", c, len(got)); items += got
        log("ai_pet saved", save("ai_pet", items, 900))
    if "fake_pet" in what:
        items = []
        for c in ["Drawings of cats", "Paintings of cats", "Cartoon cats", "Cats in anime and manga", "Cats in art",
                  "Sculptures of cats", "Statues of cats", "Cat figurines", "Stuffed toy cats", "Maneki-neko",
                  "Cats in heraldry", "Cat silhouettes", "Pixel art of cats",
                  "Drawings of dogs", "Paintings of dogs", "Cartoon dogs", "Dogs in anime and manga", "Dogs in art",
                  "Sculptures of dogs", "Statues of dogs", "Dog figurines", "Stuffed toy dogs", "Dogs in heraldry",
                  "Balloon dogs", "Dog silhouettes"]:
            got = commons_cat(c, 1, 150, seen); log("commons", c, len(got)); items += got
        for q in ["cat drawing", "dog drawing", "cat cartoon", "dog cartoon", "anime cat", "anime dog", "cat illustration",
                  "dog illustration", "cat painting", "dog painting", "kitten drawing", "puppy cartoon"]:
            got = openverse(q, "illustration", 3); log("openverse", q, len(got)); items += got
        log("fake_pet saved", save("fake_pet", items, 1500))
    if "fake_pet_more" in what:  # Commons thumbnails come slowly, so more Openverse searches for the same class
        items = []
        for q in ["cat sketch", "dog sketch", "cat watercolor", "dog watercolor", "cat clipart", "dog clipart",
                  "kitten cartoon", "puppy drawing", "cat comic", "dog comic", "kawaii cat", "chibi dog", "cat pencil drawing",
                  "dog pencil drawing", "cat digital art", "dog digital art", "cat vector", "dog vector"]:
            got = openverse(q, "illustration", 2); log("openverse", q, len(got)); items += got
        for q in ["cat figurine", "dog figurine", "cat statue", "dog statue",
                  "cat sculpture", "dog sculpture", "cat mural", "dog mural", "cat graffiti", "dog graffiti",
                  "lucky cat figure", "maneki neko"]:
            got = openverse(q, "photograph", 2); log("openverse", q, len(got)); items += got
        log("fake_pet saved", save("fake_pet", items, 2500))
    if "other_animal" in what:
        items = []
        for q in ["rabbit", "hamster", "guinea pig", "parrot", "budgerigar", "chicken", "duck", "goat", "cow", "horse",
                  "sheep", "pig", "tortoise", "goldfish", "lizard", "snake", "monkey", "squirrel", "deer", "fox", "tiger",
                  "lion", "bear", "elephant", "mouse", "ferret", "hedgehog", "owl", "pigeon", "frog", "otter", "raccoon"]:
            got = openverse(q + " animal", "photograph", 2); log("openverse", q, len(got)); items += got
        log("other_animal saved", save("other_animal", items, 1500))
    if "no_animal" in what:  # everyday scenes with no animal (COCO's server was too slow to use)
        items = []
        for q in ["living room", "kitchen", "street", "car", "food", "people", "portrait", "landscape", "building",
                  "furniture", "toys", "garden", "beach", "office", "shop", "bicycle", "flowers", "computer",
                  "bedroom", "market", "road", "sky", "sofa", "shoes", "bottle", "book", "children playing", "rain"]:
            got = openverse(q, "photograph", 2); log("openverse", q, len(got)); items += got
        log("no_animal saved", save("no_animal", items, 1200))
    # "general_*": UNLABELLED pictures for distillation only (step 28 --extra), so the small model also copies DINOv2 on
    # drawings, other animals and scenes. Different search words from the classes above; near-copies of the test
    # pictures are removed before training (step 28b). Never used to train or test the photo checks.
    GEN = {"general_animals": ("photograph", ["bunny", "wild bird", "zoo animal", "farm animal", "butterfly", "aquarium fish",
                                              "reptile", "wildlife", "pony", "donkey", "camel", "kangaroo", "panda", "zebra",
                                              "giraffe", "penguin", "eagle", "turtle", "crab", "insect", "seal", "monkey zoo"]),
           "general_art": ("illustration", ["drawing", "sketch", "cartoon character", "anime", "illustration", "comic",
                                            "watercolor", "children drawing", "doodle", "poster", "mascot", "clipart",
                                            "animal drawing", "animal cartoon", "bird illustration", "horse painting"]),
           "general_scenes": ("photograph", ["interior", "city street", "shop front", "parking", "table", "plate of food",
                                             "fruit", "document", "sign", "selfie", "group photo", "school", "farm", "forest",
                                             "mountain", "river", "night city", "cage", "kennel", "toy figure", "plush toy",
                                             "statue", "sculpture", "lego"]),
           "general_animals2": ("photograph", ["bird", "duck pond", "horse riding", "cattle", "goat farm", "chickens", "parrot cage",
                                               "rabbit hutch", "hamster cage", "lizard", "deer", "squirrel park", "otter", "owl",
                                               "pigeon street", "monkey temple", "elephant", "tiger zoo", "bear", "fox wildlife"]),
           "general_art2": ("illustration", ["pet portrait", "kids cartoon", "manga", "pixel art", "logo", "emoji", "sticker",
                                             "greeting card", "book illustration", "fantasy art", "digital painting", "line art",
                                             "vintage illustration", "animal sticker", "cute animal cartoon"]),
           "general_scenes2": ("photograph", ["veterinary clinic", "pet shop", "backyard", "porch", "garage", "blanket", "bed",
                                              "car interior", "restaurant", "classroom", "bus", "bridge", "temple", "grass lawn",
                                              "cardboard box", "plastic basket", "laundry", "hand holding phone", "stuffed animal",
                                              "figurine", "toy car", "doll"])}
    for g, (cat, qs) in GEN.items():
        if g in what:
            items = []
            for q in qs:
                got = openverse(q, cat, 2); log("openverse", q, len(got)); items += got
            log(g, "saved", save(g, items, 1200))
    log("done")
