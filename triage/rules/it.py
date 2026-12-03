"""Italian: the word lists the gate and the two escalation rules read.

Written on 30 Nov from the language, the way es.py was, before reading any
Italian review it is scored on: the 60 Italian rows of data/generated_reviews.csv
are a test of these lists, not where they came from. Not yet checked by a native
speaker. Accents are optional throughout ([eè], [aà]): reviewers drop them.
The skincare words were added on 1 Dec, the same way.
"""

# ---------------------------------------------------------------------------
# The gate: fault language
# ---------------------------------------------------------------------------
# "difetto" alone is not here: "l'unico difetto è il prezzo" (the only flaw is the
# price) is the commonest way to praise something in Italian. "non si scalda" is
# left out too: for anything worn on the skin it is praise.
FAULT_PATTERNS: tuple[str, ...] = (
    r"\bnon (?:mi |gli |le )?(?:funziona|funzionava|funzionano)\b|\bnon (?:mi |gli |le )?va pi[uù]\b",
    r"\b(?:ha |aveva )?smesso di (?:funzionare|caricare|caricarsi|accendersi|girare|rispondere|scaldare|vibrare"
    r"|bollire|soffiare|aspirare|connettersi|collegarsi|suonare)\b",
    r"\bnon (?:si )?(?:accende|carica|avvia|connette|collega|gira|risponde)(?: pi[uù])?\b",
    r"\bnon (?:riesco|sono riuscit[oa]|c'[eè] verso|c'[eè] modo) (?:a|di) (?:caricarl[oa]|accenderl[oa])\b",
    r"\brott[oaie]\b(?! le scatole)|\bsi (?:[eè] )?(?:rott[oa]|rompe)\b",
    r"\bdifettos[oaie]\b|\bdifetto di fabbrica(?:zione)?\b",
    r"\bguast[oaie]\b|\bsi (?:[eè] )?guastat[oa]\b",
    r"\bmalfunzionament[oi]\b|\bmal funzionamento\b",
    r"\b(?:[eè]|era|arrivat[oa]) mort[oa]\b|\bmort[oa] dopo\b",
    r"\bbatteria\b.{0,25}\b(?:non dura|non tiene|mort[ao]|si scarica (?:subito|in fretta)|gonfi\w*)",
    r"\bcrepat[oa]\b|\bcrepe\b|\bincrinat[oa]\b|\bspaccat[oa]\b|\bsi (?:[eè] )?(?:crepat|incrinat|spaccat)[oa]\b",
    r"\bperde (?:acqua|liquido)\b|\bgocciola\b",
    r"\bsi spegne (?:da sol[oa]|da s[eé]|dopo|ogni|continuamente|di colpo|all'improvviso)\b",
    r"\bsi (?:[eè] )?bloccat[oa]\b|\bsi blocca\b|\binceppat[oa]\b|\bsi (?:[eè] )?inceppat[oa]\b|\bsi inceppa\b",
    r"\b(?:puzza|odore|sa) di bruciato\b",
    # Skincare: the faulty-unit kinds in LABEL_RULEBOOK.md section 1.
    r"\b(?:pompa|pompetta|dosatore|erogatore)\b.{0,30}\bnon (?:funziona|esce|scende|eroga)\b|\bnon esce niente\b",
    r"\bschiacciat[oa]\b|\bammaccat[oa]\b|\bin (?:mille )?pezzi\b|\brovesciat[oa]\b|\bfuoriuscit[oa]\b",
    r"\bsenza (?:il )?sigillo\b|\bsigillo\b.{0,25}\b(?:rott[oa]|mancante|aperto|manca)\b|\bgi[aà] (?:stat[oa] )?apert[oa]\b",
    r"\brancid[oa]\b|\bmuffa\b|\bandat[oa] a male\b|\bseparat[oa]\b|\b(?:puzza|odore|odorava|sa)\b.{0,15}\b(?:di rancido|acido|strano|cattivo)\b",
    r"\bscadut[oa]\b|\bdata di scadenza\b.{0,30}\b(?:passat|superat|vicin)",
)

# ---------------------------------------------------------------------------
# The defect report: what kind of fault
# ---------------------------------------------------------------------------
# The same names as in English, so a fault is counted once in either language.
FAULT_TYPES: dict[str, str] = {
    "battery or charging": r"\bbatteri[ae]\b|\b(?:ri)?caric(?:a|are|atore|ava|arsi)\b",
    "stopped working": r"\bsmesso di\b|\bnon (?:mi )?funziona(?:va|no)?\b|\bnon (?:si )?(?:accende|avvia|risponde)\b"
    r"|\bmort[oa]\b|\bmalfunzionament[oi]\b|\bguast[oa]\b",
    "physical damage": r"\brott[oaie]\b|\bsi [eè] rott[oa]\b|\bcrepat[oa]\b|\bincrinat[oa]\b|\bspaccat[oa]\b"
    r"|\bsi (?:[eè] )?staccat[oa]\b",
    "packaging": r"\bpompa\b|\bdosatore\b|\berogatore\b|\bsigillo\b|\btappo\b|\b(?:barattolo|flacone|tubetto|vasetto)\b.{0,30}"
    r"\b(?:rott[oa]|crepat[oa]|schiacciat[oa]|perde)\b",
    "spoiled or expired": r"\brancid[oa]\b|\bandat[oa] a male\b|\bseparat[oa]\b|\bscadut[oa]\b|\bscadenza\b",
    "leak, water or rust": r"\bperde acqua\b|\bgocciola\b|\bruggine\b|\barrugginit[oa]\b|\bmuffa\b",
    "app or connection": r"\bapp\b|\bapplicazione\b|\bbluetooth\b|\bconnett\w*|\bcollegament\w*|\bsincronizz\w*",
    "harm to the user": r"\bscoss[ae]\b|\bustion\w*|\bscottat\w*|\bbruciat\w*|\bdolore\b|\bfa male\b|\bbrufoli\b|\bgonfi\w*|\borticaria\b",
}

# ---------------------------------------------------------------------------
# The adverse-effect rule
# ---------------------------------------------------------------------------
# Bleeding is not after "di" ("ha smesso di sanguinare" is praise). A shock with
# "da" counts even negated, as in Spanish: "dicono che non dà la scossa, ma..."
ADVERSE_PATTERNS: tuple[str, ...] = (
    r"\bustion[ei]\b|\bscottatur[ae]\b",
    r"\b(?:occhi|palpebre|labbra|viso|faccia)\b.{0,20}\bgonfi[oae]?\b|\bmi si (?:sono )?gonfiat[eiao]\b|\bantistaminic[oi]\b",
    r"\bvescic(?:a|he)\b",
    r"(?<!di )\bsanguin(?:a|ava|ato|are|ano)\b",
    r"\bscoss[ae] (?:elettric[ah]e?|forti?)\b",
    r"\b(?:d[aà]|danno|dava|ha dato|mi d[aà]|mi ha dato|prendo|ho preso) (?:la |una |delle )?scoss[ae]\b",
    r"\bfolgorat[oa]\b",
    r"\bsurriscald\w*|\bsi scalda (?:troppo|tantissimo)\b",
    r"\besplo\w*|\bha preso fuoco\b|\b(?:ha fatto|fa|faceva|usciva|esce) (?:del )?fumo\b|\bscintill\w*",
    # Not "allergi..." alone: every language is read on every review, and it
    # matches English "allergies", which is hay fever far more often than the device.
    r"\breazione allergica\b|\borticaria\b|\beruzion[ei] cutane[ae]\b"
    r"|\bmi ha (?:dato|causato|provocato) (?:un'|una )?allergia\b",
    r"\bmi (?:ha |hanno )?(?:dato|causato|provocato|fatto venire) (?:un |il |la |delle )?"
    r"(?:mal di testa|emicrania|nausea|vertigini|capogiri)\b",
    r"\bintorpidit[oa]\b|\bintorpidimento\b",
)

# The wider net, kept only when the clause before holds no negator or hedge: pain,
# irritation, a breakout after use. All of these are also everywhere in praise
# ("senza dolore", "non irrita", "meno brufoli").
ADVERSE_LOOSE_PATTERNS: tuple[str, ...] = (
    # Burns read here, not in the list above: "non mi brucia" is sunscreen praise.
    # "mi sono scottata" (I got sunburnt) is left out: a sunscreen that did not
    # protect is disappointing results, not a reaction (rulebook section 6).
    r"\bmi ha (?:bruciat[oa]|scottat[oa])\b|\bmi (?:brucia|bruciava|scotta)\b|\bha bruciato (?:la|mia) pelle\b",
    r"\bmi si [eè] (?:arrossat|irritat|gonfiat)[oa]\b",
    r"\b(?:sono andat[oa]|sono dovut[oa] andare|ho chiamato) (?:dal|al|in) (?:medico|dermatologo|farmacia|pronto soccorso)\b",
    r"\bmi (?:fa|faceva|ha fatto) male\b|\bfa male\b|\bdolore\b|\bdolori\b|\bdoloros[oa]\b",
    r"\birritazion[ei]\b|\b(?:[eè]|era|rimasta|diventata) (?:molto |un po' )?(?:irritat|arrossat)[oa]\b"
    r"|\bmi (?:ha )?irrita(?:to)?\b|\b(?:mi )?(?:ha |hanno )?(?:causato|provocato|lasciato) (?:un |del |dei )?rossor[ei]\b",
    r"\bprurito\b|\bbruciore\b|\bmi (?:prude|pizzica|pizzicava)\b",
    r"\bmi (?:sono (?:venut|uscit)i|ha fatto venire|ha fatto uscire)\b.{0,20}\b(?:brufoli|brufoletti|acne|puntini)\b",
)
# What, in the clause before a loose match, turns it into praise, a worry, or how
# things were before the device.
ADVERSE_NEGATOR = (
    r"\b(?:non|senza|mai|niente|nulla|n[eé]|nessun[oa]?|meno|evit\w*|previene|riduc\w+|allevi\w+|calm\w+"
    r"|elimin\w+|tolt\w+|sbarazz\w+|liberat\w+|contro|combatt\w+|miglior\w*|smesso di|paura|temevo|nel caso"
    r"|potrebbe|forse|altr[oiea]|precedente"
    r"|vecchi[oa]|prima)\b"
)
# What, right after a loose match, says it was nothing, is gone, or is normal.
ADVERSE_MITIGATED = (
    r"^.{0,50}?(?:\bnon (?:mi )?fa male|\bnulla di grave|\bniente di grave"
    r"|\bnon (?:[eè]|era) (?:cos[iì] |molto |per niente )?(?:grave|doloroso|fastidioso|forte)"
    r"|\bscompa|\bpassa subito|\b[eè] normale)"
)
# Where one clause ends, for reading the clause before a loose match.
CLAUSE_BREAK = r"[.!?;\n]|\b(?:ma|per[oò]|anche se|tuttavia)\b"

# ---------------------------------------------------------------------------
# The repeat-failure rule
# ---------------------------------------------------------------------------
# As in English, a repeat marker and a failure together: "è il secondo che compro"
# alone is a loyal customer.
REPEAT_FAIL = (
    r"(?:non funziona|smesso di funzionare|si [eè] rott[oa]|rott[oa]|guast[oa]|si [eè] guastat[oa]"
    r"|lo stesso (?:problema|difetto|guasto)|la stessa cosa|rancid[oa]|acid[oa]|separat[oa]|acquos[oa]|muffa"
    r"|odore (?:diverso|strano)|divers[oi])"
)
REPEAT_PATTERNS: tuple[str, ...] = (
    r"\b(?:me |mi )?(?:l'hanno|lo hanno|la hanno|l'ho) (?:sostituit|cambiat)[oa]\b.{0,60}"
    r"\b(?:di nuovo|ancora|anche|uguale)\b.{0,40}" + REPEAT_FAIL,
    r"\b(?:second[oa]|terz[oa]) (?:prodotto|apparecchio|dispositivo|pezzo|unit[aà])\b.{0,60}" + REPEAT_FAIL,
    r"\b(?:il|la|quell[oa]) (?:nuov[oa]|sostitut[oa]|di ricambio|in sostituzione)\b.{0,60}"
    r"\b(?:anche|di nuovo|ancora)\b.{0,30}" + REPEAT_FAIL,
    r"\b[eè] gi[aà] (?:il|la) (?:terz[oa]|quart[oa])\b",
    r"\b(?:second[oa]|terz[oa]) (?:barattolo|flacone|tubetto|vasetto|crema|siero)\b.{0,60}" + REPEAT_FAIL,
    r"\b(?:due|tre|ultimi due|gli ultimi) (?:barattoli|flaconi|tubetti|vasetti)\b.{0,60}" + REPEAT_FAIL,
    r"\blotto (?:difettoso|sbagliato|cattivo)\b|\bhanno cambiato (?:la )?(?:formula|ricetta)\b",
)
