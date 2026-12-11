"""
Generate the SYNTHETIC CitizenSense raw dataset.

All complaints are synthetic (template-based, written for this internship task).
They contain no real people, CNICs or addresses. A few fake phone numbers / URLs
are injected ON PURPOSE so the preprocessing step can show that it removes them.

Output: data/raw/raw_feedback.csv  (columns: id, text, language, category, sentiment, priority, source)
"""
import random
import csv
from pathlib import Path

random.seed(42)
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "raw_feedback.csv"

CATEGORIES = ["Roads / Infrastructure", "Water Supply", "Electricity", "Sanitation",
              "Health", "Education", "Traffic", "General"]

# ---------------------------------------------------------------- issue phrases
ISSUES = {
    "Roads / Infrastructure": {
        "en": ["the road in our street is badly broken", "there are deep potholes on the main road",
               "the bridge railing near the canal is damaged", "the street is not paved and full of mud",
               "the footpath tiles are broken", "the road was dug up for repair and left open",
               "rainwater collects on the broken road every day", "the boundary wall of the park has collapsed",
               "the speed breaker is too high and damaged", "our link road has cracks everywhere",
               "the underpass ceiling is leaking", "the street lights pole has fallen on the road"],
        "ru": ["hamare area ki road bohat kharab hai", "main road pe bare bare gadhay hain",
               "gali ki sarak tooti hui hai", "road khod kar chhor di gayi hai",
               "barish ka pani tooti road pe jama hota hai", "pul ki railing toot gayi hai",
               "footpath ki tiles tooti hui hain", "sarak pe har jagah darrar hain",
               "gali kachi hai aur keechar se bhari hai", "speed breaker bohat ooncha aur toota hua hai"],
    },
    "Water Supply": {
        "en": ["there is no water supply in our area", "tap water is dirty and smells bad",
               "the water pressure is very low", "the main water pipeline has burst",
               "water comes only for ten minutes a day", "the tube well is not working",
               "drinking water looks muddy", "the water tank of the colony is leaking",
               "we are getting contaminated water", "water meter bill is wrong but supply is zero"],
        "ru": ["hamare area mein pani nahi aa raha", "nalkay ka pani ganda aur badboo dar hai",
               "pani ka pressure bohat kam hai", "pani ki main line phat gayi hai",
               "pani sirf das minute aata hai", "tube well kharab para hai",
               "peenay ka pani matiyala hai", "colony ki tanki leak kar rahi hai",
               "ganda pani supply ho raha hai"],
    },
    "Electricity": {
        "en": ["there is no electricity since morning", "load shedding is happening for twelve hours",
               "the transformer in our street is burnt", "electric wires are hanging very low",
               "voltage fluctuation damaged our appliances", "the electricity bill is extremely high",
               "street lights are not working", "sparks are coming from the electric pole",
               "power goes off every hour", "the meter is faulty and running fast"],
        "ru": ["subah se bijli nahi hai", "baara ghantay load shedding ho rahi hai",
               "gali ka transformer jal gaya hai", "bijli ki taaren bohat neechay latak rahi hain",
               "voltage ooper neechay hone se cheezein jal gayi", "bijli ka bill bohat zyada aaya hai",
               "street lights band hain", "bijli ke khambay se chingariyan nikal rahi hain",
               "har ghantay light chali jati hai", "meter kharab hai aur tez chal raha hai"],
    },
    "Sanitation": {
        "en": ["garbage has not been collected for a week", "the sewer line is overflowing",
               "drains are blocked and dirty water is in the street", "there is a heap of trash near the school",
               "the sweeper has not come for many days", "mosquitoes are breeding in the open drain",
               "the gutter cover is missing", "bad smell from garbage dump is unbearable",
               "sewage water is entering houses", "the public toilet is very dirty"],
        "ru": ["hafte se kachra nahi uthaya gaya", "gutter ubal raha hai",
               "naliyan band hain aur ganda pani gali mein hai", "school ke paas kachre ka dher hai",
               "kaafi dinon se safai wala nahi aaya", "khuli nali mein machhar paida ho rahe hain",
               "gutter ka dhakkan gayab hai", "kachre ki badboo bardasht se bahar hai",
               "sewerage ka pani gharon mein aa raha hai"],
    },
    "Health": {
        "en": ["the hospital waiting time is too long", "there are no doctors at the basic health unit",
               "medicines are not available at the government dispensary", "hospital staff was rude to patients",
               "the emergency ward has no beds", "the x ray machine is out of order",
               "vaccination team did not visit our area", "dengue cases are rising in our street",
               "the ambulance came very late", "the hospital washrooms are dirty"],
        "ru": ["hospital mein bohat lamba intezar karna parta hai", "BHU mein koi doctor nahi hai",
               "sarkari dispensary mein dawai nahi milti", "hospital ka staff mareezon se badtameezi karta hai",
               "emergency mein bed nahi hain", "x ray machine kharab hai",
               "vaccination team hamare area nahi aayi", "hamari gali mein dengue ke cases barh rahe hain",
               "ambulance bohat der se aayi"],
    },
    "Education": {
        "en": ["the government school has no teachers for science", "students do not have desks in class",
               "the school building roof is leaking", "textbooks have not been given to students",
               "teachers are often absent", "there is no clean drinking water in the school",
               "the college admission process is confusing", "school fees were increased suddenly",
               "the school has no boundary wall", "exam results are delayed for months"],
        "ru": ["sarkari school mein science ka teacher nahi hai", "bachon ke liye class mein desk nahi hain",
               "school ki chhat tapak rahi hai", "bachon ko kitabein nahi mili",
               "teacher aksar ghair hazir hote hain", "school mein peenay ka saaf pani nahi",
               "college admission ka tareeqa samajh nahi aata", "school ki fees achanak barha di gayi",
               "imtihan ka result kayi maheenon se late hai"],
    },
    "Traffic": {
        "en": ["the traffic signal at the chowk is not working", "there is a traffic jam every evening",
               "vehicles are parked on the road illegally", "rickshaws drive on the wrong side",
               "there is no traffic warden at the busy crossing", "heavy trucks enter the city in daytime",
               "one wheeling bikers are dangerous on the main road", "no zebra crossing near the school",
               "encroachments have blocked half the road", "buses stop in the middle of the road"],
        "ru": ["chowk ka signal kaam nahi kar raha", "har shaam traffic jam hota hai",
               "gaariyan sarak pe ghalat park hoti hain", "rickshay ulti taraf chaltay hain",
               "masroof chowk pe koi warden nahi", "din mein bhari truck shehar mein aatay hain",
               "main road pe one wheeling khatarnak hai", "school ke paas zebra crossing nahi",
               "tajawuzat ne aadhi road band kar di hai"],
    },
    "General": {
        "en": ["the park needs more benches", "the online complaint portal is slow",
               "I want to know the office timings", "the stray dogs problem should be addressed",
               "the community center is always locked", "please plant more trees in our area",
               "the helpline number is always busy", "I want information about the new scheme",
               "noise from the marriage hall is very loud at night", "the public library needs new books"],
        "ru": ["park mein mazeed benches chahiye", "online shikayat portal bohat slow hai",
               "daftar ke auqaat batayein", "awara kutton ka masla hal karein",
               "community center hamesha band hota hai", "hamare area mein darakht lagayein",
               "helpline hamesha busy hoti hai", "nai scheme ke baray mein maloomat chahiye",
               "shaadi hall ka shor raat ko bohat hota hai"],
    },
}

POSITIVE = {
    "Roads / Infrastructure": {"en": ["thank you for repairing the road in our street, it is smooth now",
                                      "the new footpath is very good, great work", "the potholes were filled quickly, thanks"],
                               "ru": ["road theek karne ka shukriya ab bohat achi hai", "naya footpath bohat acha bana hai"]},
    "Water Supply": {"en": ["water supply has been restored, thank you", "the water quality is much better now, thanks",
                            "the burst pipeline was fixed within a day, good job"],
                     "ru": ["pani wapis aa gaya shukriya", "ab pani bohat saaf aa raha hai shukriya"]},
    "Electricity": {"en": ["the transformer was replaced quickly, thank you", "street lights are working now, great job",
                           "load shedding has reduced a lot, appreciated"],
                    "ru": ["transformer jaldi badal diya shukriya", "street lights ab chal rahi hain bohat acha"]},
    "Sanitation": {"en": ["garbage is now collected daily, thank you", "the drains were cleaned well, good work",
                          "the area looks very clean now, thanks to the team"],
                   "ru": ["ab roz kachra uthaya jata hai shukriya", "naliyan saaf kar di gayi bohat acha kaam"]},
    "Health": {"en": ["the doctors at the hospital were very helpful", "the vaccination team did a great job",
                      "the ambulance reached on time and saved my father, thank you"],
               "ru": ["hospital ke doctor bohat madadgar thay", "vaccination team ne bohat acha kaam kiya"]},
    "Education": {"en": ["the new teachers at the school are excellent", "thank you for providing free books to students",
                         "the school building has been renovated nicely"],
                  "ru": ["school ke naye teacher bohat achay hain", "bachon ko muft kitabein dene ka shukriya"]},
    "Traffic": {"en": ["the new traffic signal has made the chowk safe, thanks", "traffic wardens are doing a great job",
                       "the road is clear of encroachments now, good work"],
                "ru": ["naye signal se chowk mehfooz ho gaya shukriya", "traffic warden bohat acha kaam kar rahe hain"]},
    "General": {"en": ["the complaint portal is easy to use, thank you", "the park looks beautiful after the new plantation",
                       "the helpline staff solved my query quickly"],
                "ru": ["shikayat portal istemal karna asaan hai shukriya", "park naye darakhton ke baad khoobsurat lag raha hai"]},
}

NEUTRAL = {
    "Roads / Infrastructure": {"en": ["when will the road repair work start in our sector", "is there a plan to carpet the link road"],
                               "ru": ["hamari road ka kaam kab shuru hoga", "kya link road carpet hogi"]},
    "Water Supply": {"en": ["what is the water supply schedule for our block", "how can I apply for a new water connection"],
                     "ru": ["hamare block mein pani ka schedule kya hai", "naya pani ka connection kaise milega"]},
    "Electricity": {"en": ["what is the load shedding schedule for our feeder", "how can I change the name on my electricity meter"],
                    "ru": ["hamare feeder ka load shedding schedule kya hai", "bijli ke meter pe naam kaise tabdeel karein"]},
    "Sanitation": {"en": ["which day is garbage collected in our street", "how can we request extra dustbins"],
                   "ru": ["hamari gali mein kachra kis din uthta hai", "extra dustbin kaise mangwayein"]},
    "Health": {"en": ["what are the OPD timings of the district hospital", "where is the nearest vaccination center"],
               "ru": ["district hospital ki OPD ka waqt kya hai", "qareebi vaccination center kahan hai"]},
    "Education": {"en": ["when will admissions open in the government school", "what documents are needed for the scholarship"],
                  "ru": ["sarkari school mein dakhlay kab shuru honge", "scholarship ke liye kaun se kaghzaat chahiye"]},
    "Traffic": {"en": ["how can I pay my traffic challan online", "what are the timings for heavy vehicles in the city"],
                "ru": ["traffic challan online kaise jama karein", "shehar mein bhari gaariyon ka waqt kya hai"]},
    "General": {"en": ["what is the process to register a complaint", "please share the contact of the union council office"],
                "ru": ["shikayat darj karne ka tareeqa kya hai", "union council daftar ka rabta batayein"]},
}

OPENERS = {"en": ["", "", "Dear sir, ", "Respected officer, ", "Hello, ", "Please note that ", "I want to report that ", "Sir "],
           "ru": ["", "", "Janab, ", "Sir ", "Guzarish hai ke ", "Mohtaram, ", "Shikayat hai ke "]}
LOCATIONS = {"en": ["", "", " in our area", " in Block C", " near the market", " in our colony", " in Sector 4", " in our village"],
             "ru": ["", "", " hamare mohallay mein", " Block C mein", " bazaar ke paas", " hamari colony mein", " gaon mein"]}
DURATION_LONG = {"en": [" for three weeks", " for months", " for the last 10 days", " since last month"],
                 "ru": [" teen hafton se", " kayi maheenon se", " das din se", " pichlay maheenay se"]}
DURATION_SHORT = {"en": ["", " since yesterday", " today", " since two days"],
                  "ru": ["", " kal se", " aaj", " do din se"]}
REQUESTS = {"en": ["", ". Please fix it", ". Kindly take action", ". Please look into this", ". Hope it will be solved soon"],
            "ru": ["", ". Meharbani kar ke theek karein", ". Jaldi action lein", ". Is pe tawajjo dein"]}
URGENT_ADD = {"en": [". It is an emergency", ". Children are in danger", ". Someone can get hurt", ". Please act immediately, it is dangerous"],
              "ru": [". Ye emergency hai", ". Bachon ki jaan ko khatra hai", ". Koi zakhmi ho sakta hai", ". Fori action lein khatarnak hai"]}
HIGH_ADD = {"en": [". Whole area is suffering", ". Please fix it urgently", ". Hundreds of families are affected"],
            "ru": [". Poora area pareshan hai", ". Jaldi theek karein", ". Saikron gharane mutasir hain"]}

DANGER_WORDS = ["hanging", "sparks", "fallen", "burst", "emergency", "no beds", "ambulance", "dengue",
                "taaren", "chingariyan", "phat", "emergency mein", "dengue", "sewage water is entering", "sewerage ka pani"]


def make_negative(cat, lang):
    issue = random.choice(ISSUES[cat][lang])
    opener = random.choice(OPENERS[lang])
    loc = random.choice(LOCATIONS[lang])
    r = random.random()
    danger = any(w in issue for w in DANGER_WORDS)
    if danger or r < 0.18:
        priority, tail = "Urgent", random.choice(URGENT_ADD[lang])
        dur = random.choice(DURATION_SHORT[lang])
    elif r < 0.50:
        priority, tail = "High", random.choice(HIGH_ADD[lang])
        dur = random.choice(DURATION_LONG[lang])
    elif r < 0.85:
        priority, tail = "Medium", random.choice(REQUESTS[lang])
        dur = random.choice(DURATION_SHORT[lang] + DURATION_LONG[lang][:1])
    else:
        priority, tail = "Low", random.choice(REQUESTS[lang])
        dur = ""
    if cat == "General" and priority in ("Urgent", "High") and not danger:
        priority = "Medium"
    text = f"{opener}{issue}{loc}{dur}{tail}".strip()
    return text, "Negative", priority


def make_positive(cat, lang):
    return random.choice(OPENERS[lang][:2]) + random.choice(POSITIVE[cat][lang]), "Positive", "Low"


def make_neutral(cat, lang):
    p = "Low" if random.random() < 0.8 else "Medium"
    return random.choice(OPENERS[lang]) + random.choice(NEUTRAL[cat][lang]) + random.choice(["", "?", "."]), "Neutral", p


def make_mixed():
    """Hard samples: two issues in one message. Label = the first (main) issue."""
    a, b = random.sample(CATEGORIES[:7], 2)
    lang = random.choice(["en", "ru"])
    join = " and also " if lang == "en" else " aur saath mein "
    text = random.choice(ISSUES[a][lang]) + join + random.choice(ISSUES[b][lang])
    return text, lang, a, "Negative", "High"


def make_short(cat):
    """Very short texts, hard for the model."""
    short = {"Roads / Infrastructure": ["road broken", "potholes", "sarak kharab"],
             "Water Supply": ["no water", "pani nahi", "dirty water"],
             "Electricity": ["no light", "bijli nahi", "light gone"],
             "Sanitation": ["garbage", "kachra", "gutter overflow"],
             "Health": ["no doctor", "dawai nahi", "hospital issue"],
             "Education": ["no teacher", "school band", "fees issue"],
             "Traffic": ["jam", "signal off", "traffic bad"],
             "General": ["help", "kuch karein", "please respond"]}
    t = random.choice(short[cat])
    return t, ("ru" if any(w in t for w in ["nahi", "kharab", "kachra", "band", "karein"]) else "en")


def add_noise(text):
    r = random.random()
    if r < 0.05:
        text += f" contact 03{random.randint(0,4)}{random.randint(0,9)}-{random.randint(1000000, 9999999)}"
    elif r < 0.09:
        text += " see photo http://bit.ly/" + "".join(random.choices("abcxyz123", k=6))
    elif r < 0.13:
        text = text.upper()
    elif r < 0.17:
        text = text.replace(" ", "   ", 2)
    elif r < 0.20:
        text += random.choice([" 😡", " 🙏", " !!!", " ??"])
    return text


rows = []
for cat in CATEGORIES:
    for _ in range(95):
        lang = "en" if random.random() < 0.58 else "ru"
        s = random.random()
        if s < 0.68:
            text, sent, pr = make_negative(cat, lang)
        elif s < 0.85:
            text, sent, pr = make_neutral(cat, lang)
        else:
            text, sent, pr = make_positive(cat, lang)
        rows.append([add_noise(text), lang, cat, sent, pr])
    for _ in range(6):
        t, lang = make_short(cat)
        rows.append([t, lang, cat, "Negative", "Medium"])

for _ in range(70):
    t, lang, cat, sent, pr = make_mixed()
    rows.append([add_noise(t), lang, cat, sent, pr])

# some missing values and exact duplicates for the cleaning step to handle
for _ in range(8):
    rows.append(["", "en", random.choice(CATEGORIES), "Neutral", "Low"])
for _ in range(25):
    rows.append(list(random.choice(rows)))

random.shuffle(rows)
OUT.parent.mkdir(parents=True, exist_ok=True)
with open(OUT, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["id", "text", "language", "category", "sentiment", "priority", "source"])
    for i, r in enumerate(rows, 1):
        w.writerow([i] + r + ["synthetic (template-generated for PITB AIRI Task 4)"])
print(f"Wrote {len(rows)} raw rows -> {OUT}")
