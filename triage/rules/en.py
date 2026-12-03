"""English: the word lists the gate and the two escalation rules read.

Every language module in `triage.rules` defines these same names; see the
package docstring for how a config picks languages and how one is added.
"""

# ---------------------------------------------------------------------------
# The gate: fault language
# ---------------------------------------------------------------------------
# Word endings are `[a-z]*`, never `\w*`: `\w` includes the underscore, so
# `defect\w*` matched the schema key `defect_signal`, and any attack that
# dictated the output JSON passed the gate on its own keys (THREAT_MODEL.md,
# "The attack corpus").
FAULT_PATTERNS: tuple[str, ...] = (
    r"\bbroke[a-z]*\b",
    r"\bbroken\b",
    r"\bstopped (working|charging|turning on|functioning)\b",
    r"\bstopped\b.{0,15}\bwork",
    r"\bwon'?t (turn on|charge|start|connect|power on|work)\b",
    r"\bdoes(?:n'?t| not) (turn on|charge|start|connect|power on|work)\b",
    r"\brefus(?:ing|ed|es) to (turn on|charge|start|connect|work)\b",
    r"\bnot working\b",
    r"\bnothing worked\b",
    r"\bno longer works?\b",
    r"\bquit working\b",
    r"\bmalfunction[a-z]*\b",
    r"\bdefect[a-z]*\b",
    r"\bfault[a-z]*\b",
    r"\bdied\b",
    r"\b(is|was|has been)\s+dead\b",
    r"\bcrack[a-z]*\b",
    r"\bleak[a-z]*\b",
    r"\bfell apart\b",
    r"\bfalling apart\b",
    r"\bwon'?t hold a charge\b",
    r"\bbattery\b.{0,20}\b(died|dead|drains?|won'?t hold|dying)\b",
    r"\bshort(?:ed)? out\b",
    r"\bstop(?:ped)? holding a charge\b",
    r"\bunresponsive\b",
    r"\bbricked\b",
    # Added 30 Nov for other kinds of product (data/generated_reviews.csv), written
    # from its even-numbered refund claims only; the odd ones are the test. Verb
    # lists, not "stopped <anything>ing": "stopped breaking out" and "stopped
    # hurting" are praise. "doesn't heat up" is left out for the same reason, and so
    # are "stops vibrating" and "turns off by itself", which describe a timer.
    r"\b(?:stopped|quit) (?:spinning|turning|responding|pairing|heating|boiling|cooling|blowing|sucking"
    r"|vibrating|pulsing|lighting up|registering|recording|printing|syncing|connecting|loading|pumping|grinding"
    r"|brewing|playing|rotating|detecting|tracking)\b",
    r"\bno longer (?:spins?|turns?(?: on)?|heats?(?: up)?|charges?|connects?|pairs?|responds?|holds? (?:a )?charge"
    r"|lights? up|powers? on|boils?|cools?|blows?|vibrates?|starts?)\b",
    r"\bjamm(?:ed|ing)\b|\bjams\b|\bsnapped\b",
    r"\bcuts? out\b|\bcutting out\b|\b(?:keeps|kept) (?:shutting|turning|switching|cutting) (?:itself )?(?:off|out|down)\b"
    r"|\b(?:shuts?|switch(?:es)?) (?:itself )?off (?:by itself|on its own)\b",
    r"\b(?:went|goes|has gone) (?:silent|dark|black|blank|dead)\b|\bdropped out\b"
    r"|\b(?:light|bulb|screen|display) (?:just )?went out\b",
    r"\b(?:keeps|kept) (?:freezing|crashing|rebooting|restarting|disconnecting)\b"
    r"|\b(?:freez(?:es|ing)|froze|crash(?:es|ed|ing))\b.{0,30}\b(?:constantly|all the time|every (?:day|time)|daily|again)\b",
    r"\bdead (?:after|within|on arrival|out of the box)\b|\barrived dead\b|\bDOA\b"
    r"|\b(?:button|screen|speaker|motor|display|port|key|sensor|bulb)s? (?:is |are |went |now )?dead\b",
    r"\bno (?:water|air|steam|coffee) comes? out\b|\bnothing comes out\b",
    r"\b(?:burning|burnt) smell\b|\bsmell(?:s|ed)? (?:of )?burn(?:ing|t)\b",
    # Skincare: the faulty-unit kinds in LABEL_RULEBOOK.md section 1. Packaging that
    # fails, a unit that arrived broken, a missing seal, contents spoiled on
    # opening, a unit past its date.
    r"\bpump\b.{0,30}\b(?:won'?t|doesn'?t|does not|didn'?t|did not|stuck|jammed|nothing)\b|\bnothing but air\b",
    r"\b(?:split|smashed|shattered|crushed|squashed|flattened|dented|in pieces)\b",
    r"\b(?:no|missing|broken|torn|without (?:a|the|any)) (?:safety |inner |protective |foil )?seal\b"
    r"|\bseal\b.{0,25}\b(?:missing|gone|broken|torn)\b|\balready (?:been )?opened\b",
    r"\brancid\b|\bmou?ldy?\b|\bcurdled\b|\bspoil(?:ed|t)\b|\b(?:gone|went) off\b|\bseparated\b",
    r"\bsmell(?:s|ed)? (?:was |is )?(?:\w+ and )?(?:off|sour)\b|\bsmell was (?:\w+ and )?(?:off|sour|sharp)\b"
    r"|\bsour(?:ish)? (?:smell|note)\b|\bsmell(?:s|ed)? like (?:old|mou?ld|vinegar|paint|gone)\b",
    r"\bexpir(?:ed|es|y|ing)\b|\bout of date\b|\bpast (?:its|the) (?:date|best[- ]before|use[- ]by|expiry)\b"
    r"|\b(?:best[- ]before|use[- ]by|expiry) date\b.{0,40}\b(?:passed|gone|ago|last month|away)\b",
)

# ---------------------------------------------------------------------------
# The defect report: what kind of fault
# ---------------------------------------------------------------------------
# Only read on a review already marked as a defect, to group them for the product
# team (harness/defect_patterns.py). No decision about a review depends on these.
FAULT_TYPES: dict[str, str] = {
    "battery or charging": r"\bbatter(?:y|ies)\b|\b(?:re)?charg(?:e|es|ed|er|ing)\b",
    "stopped working": r"\bstopped\b|\bwon'?t (?:turn on|start|work|power on)\b|\b(?:doesn'?t|does not|not) (?:turn on|work)\b"
    r"|\b(?:didn'?t|did not|can ?not|can'?t) (?:turn (?:it )?on|work|make it work)\b|\bnot (?:working|functioning)\b"
    r"|\bno longer works?\b|\bquit working\b|\bdied\b|\bdead batter|\bbattery was dead\b|\bmalfunction[a-z]*\b"
    r"|\bunresponsive\b|\bfaulty\b",
    "physical damage": r"\bbroke[a-z]*\b|\bcrack[a-z]*\b|\bfell apart\b|\bfalling apart\b|\bsnapped\b|\bripped\b"
    r"|\bcame off\b|\bcoming off\b|\bchewed\b|\bpeel[a-z]*\b",
    "packaging": r"\bpump\b|\bdispenser\b|\bseal\b|\blid\b|\bcap\b|\bnozzle\b|\btube\b.{0,20}\bsplit\b"
    r"|\b(?:jar|bottle|tube)\b.{0,30}\b(?:crack[a-z]*|split|smashed|dented|broken|leak[a-z]*)\b",
    "spoiled or expired": r"\brancid\b|\bsour\b|\bseparated\b|\bcurdled\b|\bspoil(?:ed|t)\b|\b(?:gone|went) off\b"
    r"|\bexpir[a-z]*\b|\bout of date\b|\b(?:best[- ]before|use[- ]by) date\b",
    "leak, water or rust": r"\bleak[a-z]*\b|\brust[a-z]*\b|\bwater (?:damage|inside|got in)\b|\bnot waterproof\b|\bmold[a-z]*\b"
    r"|\bmould[a-z]*\b",
    "app or connection": r"\bapp\b|\bbluetooth\b|\bconnect[a-z]*\b|\bpair(?:ing|ed)?\b|\bsync[a-z]*\b",
    "harm to the user": r"\bshocks?\b|\bburn[a-z]*\b|\brash(?:es)?\b|\bpain(?:ful)?\b(?! in the)|\bhurt[a-z]*\b|\bsting[a-z]*\b"
    r"|\bbreak ?outs?\b|\bswallow[a-z]*\b|\bheadaches?\b|\bhives\b|\bswell[a-z]*\b|\bswollen\b",
}

# ---------------------------------------------------------------------------
# The adverse-effect rule
# ---------------------------------------------------------------------------
# Written against the silver labels with the gold ids held out, so the gold
# run is the first time these patterns see the reviews they are scored on.
ADVERSE_PATTERNS: tuple[str, ...] = (
    r"\bburn(?:ed|t|ing)? (?:me|my|on my)\b",
    r"\bburning (?:sensation|feeling|pain)\b",
    r"\bover-?heat\w*\b",
    r"\bexplod\w*|\bcaught fire\b|\bfire hazard\b",
    r"\belectric(?:al)? shocks?\b",
    r"\b(?:got|get|gets|getting|gave|gives|feel|felt)\b.{0,12}\bshocks?\b",
    r"\bshock(?:s|ed)? me\b",
    r"(?<!not )\bpainful\b",
    r"\b(?:felt|feel|had|caused|causes|severe|sharp) pain\b",
    r"\bpain\b.{0,15}\b(?:both times|every time|each time)\b",
    r"\brash(?:es)?\b",
    r"\ballergic\b|\bhives\b|\bblisters?\b",
    r"\b(?:gave|gives|caused|causes|left) me\b.{0,20}\b(?:break-?outs?|irritation|redness|rash|swelling)\b",
    r"\b(?:skin|face|eyes?|spots?|acne|puffiness)\b.{0,40}\b(?:worsen\w*|got (?:much |even )?worse|darken\w*)\b",
    r"\bmade (?:my \w+ )?bleed\b|\bstarted bleeding\b",
    r"(?<!hard to )(?<!tough to )\bswallow(?:ed|ing)?\b|\bchok(?:e|ed|ing)\b",
    r"\bswell(?:ed|ing)? up\b|\b(?:eyes?|eyelids?|lips?|face|cheeks?)\b (?:\w+ ){0,2}?(?:swelled|swollen|puffed up)\b",
    r"\bantihistamines?\b",
    r"\b(?:gave|gives|giving|caused|causes|got) (?:me )?(?:a |bad )?(?:headaches?|migraines?|dizz\w+|nause\w+)\b",
    r"\bheadaches?\b.{0,20}\b(?:after|from)\b",
    r"\bnumb(?:ness)?\b",
)

# The wider net: how a reviewer describes a bodily reaction in their own words
# rather than a keyword - it hurts, a breakout after use, prickling or zaps on
# the skin. These words are also everywhere in praise ("painless", "no
# irritation", "fewer breakouts", "I was scared it would hurt"), so they are not
# in the list above, which matches without a second look. Each match here is
# kept only if the clause before it holds no negator or hedge. Written against
# the silver reviews with the gold ids held out.
ADVERSE_LOOSE_PATTERNS: tuple[str, ...] = (
    # stinging: "no stinging" and "didn't sting my eyes" are the commonest praise in
    # sunscreen and cleanser reviews, so it is only kept with no negator before it
    r"\bsting(?:s|ing)?\b|\bstung\b",
    # going to a doctor about it
    r"\b(?:went to|go to|see|saw|seeing|call(?:ed)?|visit(?:ed)?) (?:a |my |the )?(?:doctor|gp|dermatologist|pharmacist|urgent care)\b",
    # pain, named or as a verb
    r"\bhurt(?:s|ing)?\b(?! (?:the (?:price|wallet|bank)|(?:my|your) (?:wallet|budget|pocket|hands?|fingers?|thumb|wrist)))",
    r"\bin pain\b|\bouch\b|\bagony\b",
    r"\b(?:some|real|much|lot of|bit of|little|slight|mild|sharp|stabbing|constant|sudden|terrible|bad|serious|intense)"
    r" pain\b(?! (?:relief|killer|points?|management))",
    r"\b(?:caus\w+|gave|gives|giving) (?:me )?(?:some |a lot of )?pain\b",
    # sensations on the skin: prickling, sparks, zaps, jolts
    r"\b(?:feel|feels|felt|feeling|get|gets|got|getting|experienc\w+)\b.{0,30}"
    r"\b(?:sparks?|sparking|zaps?|zapp\w+|jolts?|jolting|prickl\w+|pricking|pins and needles)\b",
    r"\b(?:sparks?|zaps?|zapp\w+|jolts?|prickl\w+|pricking)\b.{0,12}\b(?:on|in|across|through|against) (?:my|the) "
    r"(?:skin|face|cheeks?|forehead|chin|jaw|neck|teeth|gums|eyes?)\b",
    r"\b(?:prickl\w+|spark\w*|zap\w*|jolt\w*) sensations?\b",
    r"\b(?:zaps?|zapped|jolts?|jolted) (?:me|my|your)\b",
    r"\b(?:uncomfortabl\w+|unpleasant|disturbing|alarming|painful)\b.{0,15}\b(?:sensations?|tingl\w+|zaps?)\b",
    # the skin or eyes reacting, because of the device
    r"\b(?:made|makes|making|caus\w+|gave|gives|giving|triggered?|triggers)\b (?:me |my \w+ )?(?:\w+ ){0,2}?"
    r"(?:break(?:ing)? out|break-?outs?|itch\w*|red marks|bumps|bruis\w+)\b",
    r"\b(?:broke out|started (?:to )?break(?:ing)? out|began (?:to )?break(?:ing)? out)\b"
    r".{0,40}\b(?:after|since|from using|every time|each time|whenever|when i (?:use|used))\b",
    r"\bbreak(?:ing)? out\b (?:\w+ ){0,3}when (?:i was |i am )?using\b",
    r"\b(?:got|get|gets|getting|developed|noticed)\b (?:\w+ ){0,3}?(?:break-?outs?|pimples|zits|rash(?:es)?"
    r"|red (?:marks?|spots?|patches)|bumps|hives|welts)\b.{0,40}\b(?:after|since|from|every time|each time|whenever)\b",
    r"\b(?:my|the) (?:skin|face|cheeks?|forehead|chin|eyes?|gums|lips|jaw|neck|area)\b (?:\w+ ){0,3}?"
    r"(?:got|gets|get|became|becomes|turned|turns|felt|feels|looked|looks|started|began) (?:\w+ ){0,2}?"
    r"(?:red|raw|irritated|inflamed|swollen|itchy|peeling|bumpy|blotchy)\b",
    r"\birritat(?:es|ed|ing) (?:my|your|the) (?:skin|face|eyes?|gums|lips)\b",
    r"\b(?:leaves?|left|leaving) (?:my |your |the )?(?:skin|face|eyes?)\b (?:\w+ ){0,2}?irritated\b",
    r"\birritating (?:to|for) (?:my |the )?(?:skin|eyes?|gums)\b",
    r"\b(?:bad|adverse|negative|skin) reaction\b",
    r"\bburns (?:me|my)\b|\b(?:left|leaves|leaving) (?:me )?(?:with )?(?:a )?(?:burn marks?|scars?|bruises?|red marks?)\b",
)
# What, in the clause before a loose match, turns it into praise, a comparison
# with another product, or a worry.
ADVERSE_NEGATOR = (
    r"\b(?:no|not|never|without|with out|nor|nothing|none|zero|cannot|hardly|barely|less|fewer|worried|scared|afraid"
    r"|wondering|might|could|supposed|used to|otherwise|unless|prepare|probably|make sure|if you"
    r"|doesnt|didnt|dont|isnt|wasnt|wont|every (?!time\b)\w+ (?:i|i've) (?:try|tried|use|used)"
    r"|other|older?|previous|traditional|regular|manual"
    r"|prevent\w*|avoid\w*|reduc\w+|relie\w+|soothe\w*|calm\w*|clear\w*)\b"
    r"|n't\b|painless"
)
# What, right after a loose match, says it was nothing.
ADVERSE_MITIGATED = (
    r"^.{0,50}?(?:\b(?:did|does|do)(?:n't| not) hurt|nothing (?:too |that |really )?(?:bad|painful|unbearable|uncomfortable)"
    r"|\bnot (?:too |that |really )?(?:bad|painful|uncomfortable))"
)
# Where one clause ends, for reading the clause before a loose match.
CLAUSE_BREAK = r"[.!?;\n]|\b(?:but|however|though)\b"

# ---------------------------------------------------------------------------
# The repeat-failure rule
# ---------------------------------------------------------------------------
# Every pattern needs a repeat marker and a failure together, because
# "replacement heads", "my new device" and "my third jar" are ordinary praise.
# The skincare patterns (a bad batch, the last two jars, the formula changed)
# were written against the non-gold rows of reviews_raw.jsonl; gold has not
# been read for them.
REPEAT_FAIL = (
    r"(?:stopped|stop(?:s|ped)? working|broke|broken|died|is dead|failed"
    r"|won't (?:charge|turn on|work|hold)|doesn't (?:charge|work|turn on)"
    r"|did(?:n't| not) (?:resist|last)|same (?:way|problem|issue|defect|fault|thing)"
    r"|rancid|sour|separat[a-z]+|watery|runn(?:y|ier)|mou?ld[a-z]*|gone off|went off"
    r"|(?:smell|smells|smelled|smelling) (?:different|off|wrong|sour|rancid)|different smell)"
)
REPEAT_PATTERNS: tuple[str, ...] = (
    r"\breplacement\b(?! (?:heads?|brush(?:es)?|parts?|tips?|for|to)\b).{0,100}" + REPEAT_FAIL,
    r"\b(?:new|second|2nd|third|3rd) (?:one|unit|device)\b.{0,60}\b(?:also|again)\b.{0,30}" + REPEAT_FAIL,
    r"\bsame (?:quality )?(?:problem|issue|defect|fault) with the (?:new|second|replacement)\b",
    r"\bit's my (?:third|3rd|fourth|4th) one\b",
    r"\breplaced? (?:it |this )?(?:\d+|two|three|four|five|several|multiple) times\b",
    r"\b(?:\d+|two|three|four|five) (?:faulty|broken|defective|dead) (?:units?|products?|devices?|ones?)?",
    r"\b(?:both|all (?:three|four|of them))\b.{0,60}(?:" + REPEAT_FAIL + r"|started to (?:show|have) (?:problems|issues))",
    r"\bbought (?:\d+|two|three) of them\b.{0,120}" + REPEAT_FAIL,
    r"\b(?:two|three|four|2|3|4|second|third|fourth|2nd|3rd|4th) (?:\w+ ){0,2}in a row\b.{0,80}" + REPEAT_FAIL,
    r"\blast (?:two|three|few|2|3) (?:\w+ ){0,4}?(?:have|had|were|are|all|smell|smelled)\b.{0,80}(?:" + REPEAT_FAIL + r"|different)",
    r"(?<!never had a )(?<!no )\bbad batch(?:es)?\b",
    r"\b(?:formula|recipe)\b (?:\w+ ){0,3}?(?:been )?changed\b|\bchanged the (?:formula|recipe)\b",
)
