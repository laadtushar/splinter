"""EXP-001, the choice of the 4B base model: the registered metric and decision rule, applied to the replies
`scripts/modal_exp001.py` saved. No GPU, no torch, no tokenizer.

  python -m splinter.eval.exp001 <run dir>      # writes <run dir>/scores.jsonl and decision.json, prints the decision

Registration: docs/experiments/EXP-001-hinglish-register-retention.md. Run sheet, with what the registration leaves open and
what was chosen: docs/experiments/EXP-001-run-sheet.md.

The primary score is per reply: |CMI(reply) - CMI(reference)|, mean over prompts, lower is better. CMI (Das & Gambäck 2014,
https://aclanthology.org/W14-5152.pdf, equation 2) counts words, so it does not depend on a model's tokenizer:
100 x (1 - most frequent language's words / words with a language tag), and 0 when no word has one. Tags come from the word
lists below (the registration's "word-list tagger fixed in code before the run"); English words are wordfreq's 20,000 most
frequent (extra `exp001`). A word both languages use is left untagged, as the paper's dictionaries drop it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path

from .decisions import bootstrap_interval

DATA_SHA = {"train": "2518b71416816980f1df2267efa68191351044c59b23ba150f21915480385a64",
            "test": "49fce0ea31cdcfa0328bf9a2abc673c3f71bc728cc8057af13a681afed5e66a5"}  # registration, "Data"
N_TEST = 200
BOOTSTRAP, BOOTSTRAP_SEED = 10_000, 2026  # "10,000 resamples"; the seed is not registered (the split's is reused)

# `serving`: the registered tie-break, "the one with better serving support"; lower is better (run sheet, open choice 6).
# `pinned`: loads in transformers 4.57.6, the version `core[train]` pins (run sheet, "Candidate models").
# The four planned arms (registration: qwen3, gemma3; the Owner's default of 2026-12-18 adds qwen35 and gemma4: a Deviation).
# Listed in running order: gemma3 is gated and runs later, with the same library versions.
ARMS = {
    "qwen3": {"repo": "Qwen/Qwen3-4B-Base", "revision": "906bfd4b4dc7f14ee4320094d8b41684abff8539"},
    "qwen35": {"repo": "Qwen/Qwen3.5-4B-Base", "revision": "1001bb4d826a52d1f399e183466143f4da7b741b"},
    "gemma4": {"repo": "google/gemma-4-E4B", "revision": "11b8250ef59eb3ebc5dae7b21144d7b84f2c06dd"},
    "gemma3": {"repo": "google/gemma-3-4b-pt", "revision": "cc012e0a6d0787b4adcc0fa2c4da74402494554d"},
}
DEFAULT_ARM = "qwen3"
SEEDS = (0, 1, 2, 3, 4)  # registered: five seeds, averaged per prompt
CONDITIONS = ("asis", "lora")
DECIDING = "lora"
# the language model's attention and MLP projections: no vision or audio tower, no output head, and none of Qwen3.5's
# Gated-DeltaNet in_proj_*/out_proj (docs/research/infra.md section 2)
LORA_TARGETS = r"(?!.*(vision|visual|audio)).*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
SAME_VERSIONS = ("torch", "transformers", "peft", "bitsandbytes", "accelerate")


class Exp001Error(ValueError):
    """A data file, a run directory or a cell the experiment refuses."""


# --- data -------------------------------------------------------------------------------------------------------------

def load_split(data_dir: Path, name: str) -> list[dict]:
    """data/exp-001/<name>.jsonl, refused unless it is the registered file byte for byte."""
    raw = (data_dir / f"{name}.jsonl").read_bytes()
    if hashlib.sha256(raw).hexdigest() != DATA_SHA[name]:
        raise Exp001Error(f"{name}.jsonl is not the registered file (sha256 differs)")
    return [json.loads(line) for line in raw.decode("utf-8").splitlines()]


def example_ids(tok, prompt: str, completion: str) -> tuple[list[int], list[int]]:
    """(input ids, labels) with the loss on the completion and the model's own end token only ("loss on completions only")."""
    head = tok(prompt)["input_ids"]  # special tokens on: Gemma needs its <bos>
    tail = tok(" " + completion, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    return head + tail, [-100] * len(head) + tail


# --- the tagger -------------------------------------------------------------------------------------------------------
# Hand-labelled from the words of train.jsonl (never test.jsonl). Changing a list changes TAGGER_SHA256.

HINDI = frozenset("""
aa aadat aag aaj aake aakhir aaku aam aane aangan aap aapke aaram aas aata aate aati aaunga aaye aayega aayegi aayi
ab abbe abhi accha acchi acha achha achhe achhi adrak afsos aga agar agla agle agli aisa aise aisi ajeeb akela al
alag aloo andar andhera apna apne apni apun are arey arre aur awaaz awaazein aya aye
baad baahar baaki baal baar baarish baat baatein baba bacha bachana bachane bache bachpan bada badal bade badh badhai
badhiya badi bahana bahane bahar bahut bajaye baje baju baki bakwaas bakwas balti banaya banayenge banayi banata banate
banda bande banega banegi banna banne banta banti barabar baraf barish bas batana batao bataun bataya batayega bataye
batti bawaal beech bechara bechare behosh bekaar bekar bewakoof bhaag bhaai bhag bhai bhaiya bhar bhari bharke bheeg
bhej bheja bhejna bhejni bhejta bhejti bhejun bhi bhoolna bhoot bhook bhukkad bhul bhulna bigad bijli bikul bilkul
bindaas biwi bohot boht bol bola bole bolega bolenge boli bolke bolna bolne bolta bolte boojh bore boss-ji bulake
bulale bulane bulata bulate bulaye bulalein bula bura bure
chaahiye chaalu chada chahiye chahta chahte chai chaiyya chakkar chal chala chalein chalen chalenge chali chaliye
chalo chalta chalte chalti chalu chalna chalne chalega chalegi chaman chamak chammak chand chane charcha chaska
chat chaud chauk cheez cheezein chehra chhanta chhat chhod chhodo chhoot chhota chhote chhoti chhuk chill-maar
chipak chipka chirag chodo chole chomu chor chota chotu chudail chuhe chup chupke chura churaya chutti
daakhil daal daala daalo daant daanta daantengi dabba dadi dafa dalunga darr dard das daud daudta dekh dekha dekhe
dekhega dekhenge dekhi dekhke dekhna dekhne dekho dekhta dekhte dekhti dekhu dekhun dena dene denge deta dete deti
dey dhaba dhamaal dhamaka dhang dhanteras dhoka dhoond dhoondh dhoom dhund dhundh dhyan dia diya diye dil dila
dilaa dimaag dimag din dinbhar diwali diwana dobara dohre dono dopahar dost dosti dostiyan dostoon doston dukaan
dukh dukhne dum dunga dungi dur duniya
ek ekdam ekdum
faisla fakir faltu fan farak fark fassa fass fatafat fayda feku fir firse fod fukrey
gaadi gaali gaana gaane gadha gajab gale galat galti gana gand ganda gar garam garmi gaya gaye gayab gayi gham
ghabra ghanta ghante ghar ghoom ghoomne ghumne ghumte ghus ghut gir gira giri gn gobar golgappa gooo gupshup gussa
gyaan gayaa
haa haal haalat haan haar haath hadd hai hain hal halat halka ham hamara hamare hamari hamein han hanste har haseena
hasna hasne hasunga hata hatao hatke haula hawa haye hazaar hi-hai hila hilega hisaab hissa ho hoga hoge hogi hoja
hojayega hoke holi hona honge honi hoon hota hote hoti hu hua hue huh hui hum humari humare humein humne hun hungama
hunar huye
idhar ie iska iske iski ispe isse isliye issi itna itne itni
ja jaa jaag jaan jaana jaao jaate jaati jaaye jaayega jaayein jab jabki jada jadoo jaga jagah jahan jahaan jai
jaisa jaise jaisi jake jakar jal jaldi jaan jana jane janmdin jaoge jao jaoon jaunga jaun jawab jayega jayegi
jayenge jayengi jeet jeetega jeetenge jeetna jeb jhakaas jhakas jhatak jhatka jhelna jhoot jhooth jhol jhoom jigar
jiske jisko jisme jis jit jitna jitni jiya jo jod jodi jugaad jugad jungle-raj
kaafi kaaju kaam kaan kab kabar kabhi kabse kabir-das kadak kahaan kahan kahani kahe kahi kahin kahte kaise kaisa
kaisi kaju kal kalesh kalu kam kamaal kamar kami kamra kamaane kanha kar karde kardi karega karegi karein karen
karenge karke karle karlo karma karna karne karni karo karta karte karti karu karun karunga karungi karwa karwana
karwani karwaya karwayi karwayega karwayenge kariyo katli kaun kaunsa kaunsi kaunse ke keh kehna kehne kehta kehte
keliye ki kia kiche kidhar kisi kiska kiske kisne kitab kitna kitne kitni kiya kiye ko koi kon koshish kuch kuchh
kul kulhad kum kuttaa kutta kya kyaa kyon kyu kyun kyunki
la laa laaya lad ladai ladaai ladka ladke ladki ladoo lag laga lagaa lagaata lagake lagana lagao lagata lagayenge
lage lagega lagegi lagenge lagi lagna lagne lagta lagte lagti lagu lagya lalach lamba lambi lapet lasun latak lautna
laya laye le lega legi lein lekar lekin lele lelo lena lene lenge lete leti leke letein li liya liye liyo lo log
loge logo logon lootna loot lun lunga lungi
ma maa maaf maan maana maang maanne maar maarenge maare maari maarta maarte maja majaa makkhan mahol mahine main
mana manana manao mangne mangwa mar maregi marega marenge maro masti mat matar matlab maze mazaa mazaak mazak
mazedaar me mehnat mehnga mehsoos mein mera mere meri mil mila milaa milega milegi milenge milengi milenge mili
milke milkar milna milne milte milti milunga mirchi mithai mithaai mood mota mouka mouqa muh muje mujh mujhe mujhse
mukka mummy-ji mushkil mubarak muki mundi musibat
na naa naam naach nahee nahi nahin nai nakhre namkeen namumkin nana nani naraz nasha nashta nautanki naya naye
nayi neend nichod niche nikaal nikal nikala nikale nikalega nikalenge nikalna nikalne nikalta nikalte nikalwa
nikalungi nikli nikaloge nikle niklega nikli nikla
oye
paagal paak paani paap paas pad pada padaa padega padegi padenge padh padha padhai padhne pade padi padta padte
padti pagal pahunch pahuncha pahunchega pahunchegi pahunchenge pahunchna pahunchunga pahucha paisa paise pakad
pakda pakde pakka pakki pakoda pakode pal palat paneer pappu par parantha paratha paresh pareshan pass pata pataka
patake patni paunga pe peechay peeche peena peene peete pehen pehla pehle pehli pehn pe phadh phaad phasa phasi
phass phas phat phata phatak phekna phenk phir phod phodenge phodna phodne phool phurr pichla pichle pichli piche
pichkari pihu pila pilaa pilayega pilao pina pita piya pooch pooche poocha poochega poochh poochna pooche pooch
poora poore poori pucha puche puja pukka pura pure puri purana purane purani pyaar pyaara pyaas
raaz raat rab rabta raha rahan rahe rahega rahegi rahi rahke rahna rahne rahta rahte rahti rajai rakh rakha rakhe
rakhein rakhenge rakhi rakhke rakhlo rakhna rakhne rakhta rakhte rakhunga rakho rang rani rasta raste raza re reh
rehke rehna rehne rehta rehte rehti roj rok roke rokna rona rone roke rote roz roti rui rukh ruk rukja rukne rukta
saaf saal saale saalo saam saans saara saare saari saas saath sab sabar sabhi sabka sabke sabki sabko sabse sach
sachi sada sadak safed sahi saheb sahib sajna sakal sake sakta sakte sakti sala salaah samajh samajhdaar samajhte
samajhta samaj samay samjha samjhe samjhi samjho sapna sapne sapno sar sara sardi sari sasta saste sasti sata
sath sau sawaal se seedha seedhe seedhi seekh seekha seekhna seekhne sehat sham shaam shaadi shadi shak shakal
sharam shayad shayari shayri sher sheher shikayat shor shukar shukriya sikha sikhata sikhna sikhne sir simple-sa
sisak so-ja soch socha soche sochi sochke sochna sochne sochta sochti sojao sona sone sota soti subah suber suhana
sukoon sun suna sunaa sunata sunao sune sunega sunenge suni sunke sunn sunna sunne sunta sunte suraj sust suvidha
taaki taang taar taare tab tabah tabhi tabiyat tadka taiyaar taiyar tak takat tak tala tali talli tamasha tan tanha
tapri taraf tareeka tareef tarah tarika tarikh tarse tasalli tashan tauba tayaar tayar tazi teekha teen tees tehzeeb
tel tera tere teri tez thaan thak thaka thakke thali thamna than thana thand thanda thandi thapki thappad thar
tharak thi thik thikana thoda thode thodi thok thukai thumka tie tijori tikhi til tilak tinda tiranga toh toot
tootna topi tor tora tu tubhi tuj tujh tujhe tujhko tujhpe tujhse tum tumhara tumhare tumhari tumhe tumhein tumhi
tumne tumse tune tussi tyohaar tyaar
udaas udaasi udaan udd udhaar udhar uff uh ulta umar ummeed umr unka unke unki unko unhe unhein uns upar upay urf
us-ne uska uske uski usko usme usne uspe usse uss utar utha uthaaya uthana uthaoge uthaya uthayega uthega uthne
uthta uthunga utna utne utni
waah waada waapis waapas wada wagairah wagera waghera wahan wahi wahin wakai wakt wala wale wali wallah waoh wapas
wapis waqt waqai warna wasool wasoolne wasim-wasool waah waise wajah wakil wo woh wohi wohee
ya yaa yaad yaadein yaar yaara yaari yahaan yahan yahi yahin yamraj yani ye yeh yehi yun yunhi
zaalim zaban zabardast zada zaida zaroor zaroorat zaroori zarur zinda zindagi zor zordar zyada zyaada
ka tha thi ne de di mast maine chai jo sa abe pi
bata bana varna hamesha shuru aaya dega khatam kharab khud sirf theek khana hone bina kaha kare turant bhool jaye uth suno aana kha jata
asli dikha didi pasand aage maza uthna aaine leta hoye hil chillaya fikar bakchodi jaane khane intezaar jaata batata dahi likh likha kamaal
khush macha tod kapde saamne sambhal puch khol humara funda aalsi aree jaake gujiya khate mausam banani dikh leni atka fansa dekhni dikhana
khali sunata bataunga baith bachna khaya inka baitha baja gul aaja paka fataak khela chhoda thahake dikhata mano khade banane baithe
baithne insaan deke khabar maanta kis raho baj pehnu choti jeetne paya deni chakli bano unki wk dahan में के की
jaayenge banake bachke pehna gadi aapki kharch bolunga milta pehnega layenge girne kheench bhoolunga khilane khaab thandai aao taala jagta
samjhega dusre neecha inko inki dalni taiyari likhne rishte uthayenge jalaa likhega chhedna hasana isme badme hounga khona badhiya mahina
bharna sabne udta pakadna khoya banaye adhoore giraya bachao maarke laal pahaadon chalana waale bheed toota ghuma sote adhoori sochte
chupake gusse udda lagate lagane puchte bhootiya darawani kamal namaste udne zikr dara bhoolta bajega padna jagne intezaam chhupane
vagaira होलिका होली इस बार रंगों साथ हाथ माँ हँसी इससे मीठी चीज़ नहीं कोई सब
pari banaun bajaa uthaunga ghoomna hasenge banayega gehri chuke fas raasta khelte parso shuruat jitne chupchap chatne kisse himmat naha
pakke zindabad mauj chod tedhi aaungi bajaya sidha dhoop khich bhadko jeeta pahuche pyar bhaaga bhejunga lagwana andhere pani chhappa
paar chhodta bhoolenge hansi bimari khushi kinaara poochte dikhake dikhe daali poochne chhodi khaali pahad sunana sunaunga khilate
samjhana bharose khilana jhoothi dhamki lagani nasin pali todta mujhpe maarega chuna suniye khaunga kholna shudh nishana insaaf kachcha
sataana dhokha dhundne laane niklu chalenga lagayein baccha nashe paaya lao marne badla acche aayenge aaenge kasam khilayi phulka karoon
pakdega bachchon bachche jaanta mang machate barbaad aankhon walon desh lakshmi dhulai banao noor khaana aukaad dhuaan pahuch vaat
chadhna daantna khaye jalna puchta chillana darwaze phans chuka chuki khayal jaduu mangwayenge baare nashte aalu chidh umeed bolti aksar
bajke khelu chillake chupana baaton dharna asliyat manau samjhata behtar sakein kharaab pilata pagli karan bhonkta bachega rangenge bachte
jate samajhti lagayi ghanton uchal chillate padosi chupaya khayega maanti ped ugte shauk neeche shyam ghusa chupa naukri puchu tayari
manayi jiska kacha naachne pakdenge sikhane sikhayega kaal jaadu lagwa aaun bolein pahunchta namak machega karoge haske rishta teesri
konsa huwa mazboot unhone palla doodh chaal ghayab bani isko dushmani waala pohanch patthar pehenna samjhane khara padhte khatarnak
jangli dusra lagaya dikhega dikhaunga ghusne banwaya samjhaya khao shaamil zarurat khayenge rahenge faila kachre bhaagne kutton
bhoolun tadpa bulwa bharega ustaad kyuki bulaya jala bachi jati waha nipta banayein bhookh udhare dikhna sawal nachenge mach doosra
bikhre rasoi khushboo utra bayan baita gaate gadhe lassi chalunga guzar pahunchu raaste phatega bujh padne maarna maange bhor sunayi
gaon isi afwaah toda darwaza taaza kaat badhte batane paseene achanak chalaya jeena bhulne bachha khilata ladna akele phaila sikhaata
""".split())
# Both languages use these spellings: left untagged (the Hindi list may hold them; this set is checked first).
AMBIGUOUS = frozenset("are do he hi is log main me pal par pass so the to us bus band din fan mana mood sir sun tie man ban chat hum".split())
# Named entities are language independent (the paper's u): the names and places train.jsonl mentions.
NAMES = frozenset("""
aarav aditya afridi ambala amit andy animesh anjali ankit apurv arjun arpan aryan atal avisikta avneet ben bella bose
bumrah chadha chintu colombo deepti deeptish delhi dhoni dube durrani dave farhan farooq goa gurgaon hardik ind
indiranagar ishan jai jane jason jimmy kabir kat kcr khadoos kishan kohli kolkata kuldeep kylie lana liam lonavala
madonna mani marciano marvolo maruti mehra melanie michaela mirzapur moulee mumbai napoleon neha nirmal omni pakistan
pandey pant patrick pooja poonam prasid priya puneet pune rahane rahul raj raju ravi reece riddle riya rohan rohit
sachin sam sameer sammie shaheen shakespeare sharma shillong shilpa shivaji shruti siddharth sid simran soumya
somjit sonal surya tanisha takashi tegan tina toki tom valentia vikas vikram virat vicky yuvraj zaid zoya india usa
""".split())
_WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|[ऀ-ॿ]+")
TAGGER_SHA256 = hashlib.sha256(json.dumps([sorted(HINDI), sorted(AMBIGUOUS), sorted(NAMES), _WORD.pattern]).encode()).hexdigest()


def english_words() -> frozenset[str]:
    try:
        from wordfreq import top_n_list  # Apache-2.0 (code), CC BY-SA 4.0 (data)
    except ImportError:
        raise Exp001Error("wordfreq is not installed: pip install -e 'core[exp001]'") from None
    return frozenset(top_n_list("en", 20_000))


def tags(text: str, english: Collection[str]) -> list[str]:
    """One "hi" or "en" per word that has a language; digits, emoji, punctuation, names and shared or unknown words have none."""
    out = []
    for word in _WORD.findall(text.replace("’", "'")):
        w = word.lower()
        if "ऀ" <= w[0] <= "ॿ":
            out.append("hi")
        elif w in AMBIGUOUS or w in NAMES:
            continue
        elif w in HINDI:
            out.append("hi")
        elif w in english:
            out.append("en")
    return out


def cmi(text: str, english: Collection[str]) -> float:
    t = tags(text, english)
    return 100.0 * (1 - max(t.count("hi"), t.count("en")) / len(t)) if t else 0.0


def english_drift(reply: str, reference: str, english: Collection[str]) -> bool | None:
    """Registered secondary metric: Hindi share below 10% where the reference's is above 30%; None when the reference's is not."""
    def share(text):
        t = tags(text, english)
        return t.count("hi") / len(t) if t else None
    ref, got = share(reference), share(reply)
    if ref is None or ref <= 0.3:
        return None
    return got is not None and got < 0.1


# --- the run directory ------------------------------------------------------------------------------------------------

def cell_name(arm: str, seed: int | None) -> str:
    return f"{arm}__asis.json" if seed is None else f"{arm}__seed{seed}.json"


def cells_of(arms: Sequence[str]) -> list[tuple[str, int | None]]:
    return [(a, s) for a in arms for s in (None, *SEEDS)]


def excluded_name(arm: str) -> str:
    """Written by the runner when the arm ran out of memory in training under the 12 GiB cap: the only logged exclusion."""
    return f"{arm}__does_not_fit.json"


def load_runs(run_dir: Path) -> tuple[list[str], list[str], dict[tuple[str, int | None], dict]]:
    """(complete arms, excluded arms, their cells). Every planned arm must be one or the other; a short cell, another test
    file or model revision, or cells run on different library versions are refused."""
    excluded = [a for a in ARMS if (run_dir / excluded_name(a)).is_file()]
    if DEFAULT_ARM in excluded:
        raise Exp001Error(f"{DEFAULT_ARM} is excluded: the rule compares every arm with it, so there is no decision")
    arms = [a for a in ARMS if a not in excluded]
    cells, missing = {}, []
    for arm, seed in cells_of(arms):
        path = run_dir / cell_name(arm, seed)
        if not path.is_file():
            missing.append(path.name)
            continue
        cell = json.loads(path.read_text(encoding="utf-8"))
        ok = (cell.get("arm"), cell.get("seed"), cell.get("revision"), cell.get("test_sha256")) == (arm, seed, ARMS[arm]["revision"], DATA_SHA["test"])
        if not ok or len(cell.get("replies", ())) != N_TEST:
            raise Exp001Error(f"{path.name} is not a full cell of this arm, seed, model revision and test file")
        cells[arm, seed] = cell
    if missing:
        raise Exp001Error(f"missing cell(s), no decision: {', '.join(missing)}")
    if len({tuple(c.get("versions", {}).get(n) for n in SAME_VERSIONS) for c in cells.values()}) > 1:
        raise Exp001Error("the cells were run on different library versions")
    return arms, excluded, cells


# --- the analysis -----------------------------------------------------------------------------------------------------

def interval(values: Sequence[float]) -> list[float]:
    return list(bootstrap_interval(values, random.Random(BOOTSTRAP_SEED), BOOTSTRAP))


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def decide(scores: Mapping[str, Sequence[float]]) -> dict:
    """The registered rule on per-prompt scores (seed means), lower better: an arm is chosen over Qwen3-4B-Base only if the
    paired 95% interval of its difference lies wholly below 0; several such arms: the lowest mean. The 95% level is as
    registered and is not corrected for three comparisons."""
    base = scores[DEFAULT_ARM]
    diffs = {}
    for arm, s in scores.items():
        if arm != DEFAULT_ARM:
            d = [x - y for x, y in zip(s, base, strict=True)]
            diffs[arm] = {"mean": mean(d), "ci": interval(d)}
    winners = [a for a, d in diffs.items() if d["ci"][1] < 0]
    if not winners:
        return {"chosen": DEFAULT_ARM, "reason": "tie rule: no arm's interval against Qwen3-4B-Base lies wholly below 0", "vs_qwen3": diffs}
    reason = "lower primary score than Qwen3-4B-Base, interval excludes 0"
    if len(winners) > 1:
        reason += f"; lowest mean of {', '.join(winners)}"
    return {"chosen": min(winners, key=lambda a: mean(scores[a])), "reason": reason, "vs_qwen3": diffs}


def analyse(run_dir: Path, data_dir: Path, english: Collection[str] | None = None) -> dict:
    """Scores every saved reply (scores.jsonl: one row per arm, seed and prompt) and applies the rule (decision.json)."""
    english = english_words() if english is None else english
    arms, excluded, cells = load_runs(run_dir)
    seeds = SEEDS
    refs = [r["completion"] for r in load_split(data_dir, "test")]
    ref_cmi = [cmi(r, english) for r in refs]
    rows, per = [], {c: {} for c in CONDITIONS}
    report: dict = {c: {} for c in CONDITIONS}
    for (arm, seed), cell in cells.items():
        for i, reply in enumerate(cell["replies"]):
            got = cmi(reply, english)
            rows.append({"arm": arm, "seed": seed, "prompt": i, "cmi": got, "ref_cmi": ref_cmi[i], "abs_diff": abs(got - ref_cmi[i]),
                         "english_drift": english_drift(reply, refs[i], english), "tagged_words": len(tags(reply, english))})
    for arm in arms:
        for condition in CONDITIONS:
            mine = [r for r in rows if r["arm"] == arm and (r["seed"] is None) == (condition == "asis")]
            scores = [mean([r["abs_diff"] for r in mine if r["prompt"] == i]) for i in range(N_TEST)]
            drift = [r["english_drift"] for r in mine if r["english_drift"] is not None]
            per[condition][arm] = scores
            report[condition][arm] = {"mean_abs_cmi_diff": mean(scores), "ci": interval(scores),
                                      "english_drift_rate": mean(drift) if drift else None,
                                      "replies_with_no_tagged_word": sum(r["tagged_words"] == 0 for r in mine),
                                      "replies_empty": sum(not reply for s in ([None] if condition == "asis" else seeds)
                                                           for reply in cells[arm, s]["replies"]),
                                      "replies_cut_at_the_token_cap": sum(cells[arm, s].get("n_truncated", 0)
                                                                          for s in ([None] if condition == "asis" else seeds))}
        # FR-5.4, first half: greedy replies with and without the adapter; the worst seed counts. vLLM is not compared here.
        differ = min(mean([a != b for a, b in zip(cells[arm, s]["replies"], cells[arm, None]["replies"])]) for s in seeds)
        report["lora"][arm]["differs_from_asis"] = differ
        report["lora"][arm]["adapter_effect_pass"] = differ >= 0.95
    rule = decide(per[DECIDING])
    out = {"experiment": "EXP-001", "deciding_condition": DECIDING, "arms": arms, "excluded_does_not_fit": excluded,
           "interval": "95%, paired bootstrap, not corrected for three comparisons", "seeds": list(seeds), "tagger_sha256": TAGGER_SHA256,
           "reference_cmi_mean": mean(ref_cmi), "results": report, **rule,
           "asis_rule_for_information": decide(per["asis"])["chosen"]}
    (run_dir / "scores.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8")
    (run_dir / "decision.json").write_text(json.dumps(out, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="splinter.eval.exp001", description="apply EXP-001's registered rule to a run directory")
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[4] / "data" / "exp-001")
    a = ap.parse_args(argv)
    try:
        print(json.dumps(analyse(a.run_dir, a.data), sort_keys=True, indent=2))
    except Exp001Error as e:
        print(f"error: {e}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
