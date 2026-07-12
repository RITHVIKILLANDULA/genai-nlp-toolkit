"""Text Lab — the toolkit's NLP engine, exported to run live in the browser.

Instead of a static dashboard, this ships the *real* pieces of the toolkit as
JSON inside one self-contained HTML page and re-implements the small, fully
deterministic scoring math in vanilla JavaScript:

  * the extractive TextRank summarizer (tf-idf cosine graph + PageRank),
  * the lexicon sentiment scorer (negation + intensifier rules),
  * TF-IDF keyword extraction, and
  * the from-scratch logistic-regression clickbait classifier, whose learned
    vocabulary + idf + coefficients are trained here by `classifier` and
    exported so the browser can score any headline the visitor types.

A visitor edits a text box and watches all four recompute on every keystroke.
The heavy, non-deterministic part (training the classifier) happens once in
Python; everything the browser does is a pure function of the input text, so it
matches the engine exactly. No server, no libraries, no external requests.
"""
from __future__ import annotations

import json
import os

import samples
from classifier import LogisticRegression, TfidfVectorizer
from dataset import build_dataset, train_test_split
from classifier import accuracy, confusion_matrix, precision_recall_f1, roc_curve
from nlp_core import STOPWORDS
from sentiment import LEXICON, NEGATIONS, INTENSIFIERS

ACCENT = "#f472b6"   # signature pink/magenta — distinct from the other demos


# --------------------------------------------------------------------------- #
#  Train the real classifier and package everything the browser needs.
# --------------------------------------------------------------------------- #
def build_export() -> dict:
    rows = build_dataset(n_per_class=200, seed=1234)
    train, test = train_test_split(rows, test_frac=0.25, seed=7)
    Xtr_docs = [t for t, _ in train]
    ytr = [y for _, y in train]
    Xte_docs = [t for t, _ in test]
    yte = [y for _, y in test]

    vec = TfidfVectorizer(min_df=2, max_features=300).fit(Xtr_docs)
    model = LogisticRegression(lr=0.5, epochs=400, l2=0.002).fit(vec.transform(Xtr_docs), ytr)

    scores = model.predict_proba(vec.transform(Xte_docs))
    preds = [1 if s >= 0.5 else 0 for s in scores]
    acc = accuracy(yte, preds)
    cm = confusion_matrix(yte, preds)
    prec, rec, f1 = precision_recall_f1(cm)
    _, auc = roc_curve(yte, scores)

    # Dense arrays keyed by vocab index keep the JSON compact and the JS simple.
    ordered = sorted(vec.vocab, key=lambda w: vec.vocab[w])
    return {
        "clf": {
            "vocab": {w: vec.vocab[w] for w in ordered},
            "idf": [round(vec.idf[w], 6) for w in ordered],
            "w": [round(v, 6) for v in model.w],
            "b": round(model.b, 6),
            "acc": round(acc, 4),
            "auc": round(auc, 4),
            "prec": round(prec, 4),
            "rec": round(rec, 4),
            "f1": round(f1, 4),
            "n_train": len(train),
            "n_test": len(test),
            "vocab_size": len(vec.vocab),
            # a few of the strongest learned tokens, for the "why" read-out
            "top_bait": _top_tokens(vec, model, ordered, +1, 8),
            "top_news": _top_tokens(vec, model, ordered, -1, 8),
        },
        "lexicon": {k: round(v, 3) for k, v in LEXICON.items()},
        "negations": sorted(NEGATIONS),
        "intensifiers": {k: round(v, 3) for k, v in INTENSIFIERS.items()},
        "stopwords": sorted(STOPWORDS),
        "samples": SAMPLES,
    }


def _top_tokens(vec, model, ordered, sign, k):
    pairs = [(w, model.w[vec.vocab[w]]) for w in ordered]
    pairs = [(w, wt) for w, wt in pairs if (wt > 0) == (sign > 0)]
    pairs.sort(key=lambda p: p[1] * sign, reverse=True)
    return [w for w, _ in pairs[:k]]


# --------------------------------------------------------------------------- #
#  Sample texts the visitor can load with one click (chips).
# --------------------------------------------------------------------------- #
SAMPLES = [
    {
        "name": "Product review",
        "text": (
            "I really love this app and the new interface is beautiful and fast. "
            "The sync feature has become incredibly reliable and smooth over the last month. "
            "Setup was clear and the support team was genuinely helpful when I had a question. "
            "There are a few minor bugs in the export screen, but nothing too annoying. "
            "Honestly this is the best release the team has shipped, and I would recommend it to anyone."
        ),
    },
    {
        "name": "News article",
        "text": samples.ARTICLE,
    },
    {
        "name": "Clickbait",
        "text": (
            "You won't believe what this one mom did with her morning coffee. "
            "Doctors hate this simple trick and experts are absolutely stunned by the result. "
            "The shocking secret they don't want you to know will leave you speechless. "
            "Is this the reason you are still broke? Find out what happened next. "
            "This weird hack went viral overnight and it will change your life forever."
        ),
    },
    {
        "name": "Research note",
        "text": (
            "Renewable energy investment reached record levels this year as solar and wind capacity expanded. "
            "Researchers described a new machine learning model that improves translation quality for low resource languages. "
            "The central bank held interest rates steady while signaling caution about inflation and consumer spending. "
            "Local farmers adopted drip irrigation and soil sensors to cut water use during a prolonged drought. "
            "Analysts said the combined trends point to a slow but genuine shift toward a more resilient economy."
        ),
    },
]

DEFAULT_SAMPLE = 0


def render(out_path: str) -> str:
    data = build_export()
    clf = data["clf"]
    doc = (_TEMPLATE
           .replace("__ACCENT__", ACCENT)
           .replace("__DATA__", json.dumps(data))
           .replace("__DEFAULT__", str(DEFAULT_SAMPLE))
           .replace("__ACC__", f'{clf["acc"]*100:.1f}')
           .replace("__AUC__", f'{clf["auc"]:.3f}')
           .replace("__VOCAB__", str(clf["vocab_size"]))
           .replace("__NTRAIN__", str(clf["n_train"])))
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as fh:
        fh.write(doc)
    return out_path


# --------------------------------------------------------------------------- #
#  The page.  All CSS + JS + JSON inline; the JS re-implements the engine math.
# --------------------------------------------------------------------------- #
_TEMPLATE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Text Lab — live NLP in your browser</title>
<style>
 :root{--accent:__ACCENT__;--accent2:#fb7185;--bg:#0c0910;--panel:#181019;--panel2:#120b13;
   --line:#2c1f2d;--txt:#f4ecf3;--mut:#b39aac;--dim:#7a6377;--ok:#34d399;--bad:#fb7185;--warn:#fbbf24;
   --shadow:0 24px 60px -26px rgba(0,0,0,.85)}
 *{box-sizing:border-box}
 body{margin:0;background:
   radial-gradient(1200px 700px at 82% -12%,rgba(244,114,182,.22),transparent 55%),
   radial-gradient(760px 520px at -5% 108%,rgba(168,85,247,.10),transparent 55%),var(--bg);
   color:var(--txt);font:14px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Inter,sans-serif;-webkit-font-smoothing:antialiased}
 .wrap{max-width:1220px;margin:0 auto;padding:44px 24px 72px}
 .eyebrow{display:inline-flex;gap:8px;align-items:center;font-size:11px;letter-spacing:.16em;text-transform:uppercase;
   color:var(--mut);border:1px solid var(--line);border-radius:999px;padding:5px 12px}
 .eyebrow .d{width:7px;height:7px;border-radius:50%;background:var(--accent);box-shadow:0 0 12px var(--accent)}
 h1{font-size:clamp(28px,4.4vw,46px);margin:16px 0 8px;letter-spacing:-.02em;font-weight:780}
 h1 span{background:linear-gradient(90deg,var(--accent),#f9a8d4);-webkit-background-clip:text;background-clip:text;-webkit-text-fill-color:transparent}
 .lede{color:var(--mut);max-width:70ch;font-size:15px;margin:0}
 .lede b{color:var(--txt);font-weight:620}
 .stat-row{display:flex;flex-wrap:wrap;gap:26px;margin-top:22px}
 .stat b{display:block;font-size:22px;font-weight:760;font-variant-numeric:tabular-nums;letter-spacing:-.01em}
 .stat s{text-decoration:none;color:var(--dim);font-size:11px;text-transform:uppercase;letter-spacing:.07em}
 .lab{display:grid;grid-template-columns:1.05fr .95fr;gap:20px;margin-top:30px}
 @media(max-width:940px){.lab{grid-template-columns:1fr}}
 .card{background:linear-gradient(180deg,var(--panel),var(--panel2));border:1px solid var(--line);border-radius:18px;box-shadow:var(--shadow)}
 .h2{font-size:12px;text-transform:uppercase;letter-spacing:.09em;color:var(--dim);margin:0 0 14px;display:flex;justify-content:space-between;align-items:baseline}
 .h2 .hint{font-size:10.5px;letter-spacing:.05em;color:var(--dim);text-transform:none}
 /* editor */
 .editor{padding:20px 22px}
 .chips{display:flex;flex-wrap:wrap;gap:7px;margin-bottom:14px}
 .chip{border:1px solid var(--line);background:#1d1220;color:var(--mut);font:inherit;font-size:12px;
   padding:6px 12px;border-radius:999px;cursor:pointer;transition:all .15s}
 .chip:hover{border-color:var(--accent);color:var(--txt)}
 .chip.on{background:var(--accent);color:#150a12;border-color:var(--accent);font-weight:640}
 textarea{width:100%;min-height:250px;resize:vertical;background:#0f0a11;border:1px solid var(--line);border-radius:13px;
   color:var(--txt);font:14.5px/1.7 ui-serif,Georgia,"Times New Roman",serif;padding:16px 17px;outline:none;transition:border-color .15s}
 textarea:focus{border-color:var(--accent);box-shadow:0 0 0 3px rgba(244,114,182,.14)}
 .meta{display:flex;gap:16px;margin-top:11px;color:var(--dim);font-size:12px}
 .meta b{color:var(--mut);font-weight:600;font-variant-numeric:tabular-nums}
 .right{display:flex;flex-direction:column;gap:20px}
 /* summary */
 .summary{padding:20px 22px}
 .readout{font:14.5px/1.85 ui-serif,Georgia,serif;color:var(--dim)}
 .readout .s{border-radius:5px;padding:1px 2px;transition:background .3s,color .3s;cursor:default}
 .readout .s.pick{background:linear-gradient(180deg,rgba(244,114,182,.28),rgba(244,114,182,.16));
   color:var(--txt);box-shadow:inset 0 -1px 0 rgba(244,114,182,.55)}
 .comp{margin-top:12px;color:var(--dim);font-size:12px}.comp b{color:var(--accent);font-variant-numeric:tabular-nums}
 /* two small cards row */
 .duo{display:grid;grid-template-columns:1fr 1fr;gap:20px}
 @media(max-width:620px){.duo{grid-template-columns:1fr}}
 .pad{padding:20px 22px}
 /* gauge */
 .gwrap{display:flex;flex-direction:column;align-items:center;gap:6px}
 .gauge{position:relative;width:180px;height:104px}
 .glabel b{font-size:30px;font-weight:780;font-variant-numeric:tabular-nums;letter-spacing:-.02em}
 .gtag{font-size:12px;font-weight:640;padding:4px 12px;border-radius:999px}
 .gsub{color:var(--dim);font-size:11px;margin-top:2px}
 /* keyword bars */
 .kw{margin:9px 0}
 .kw .kl{display:flex;justify-content:space-between;font-size:12px;margin-bottom:4px}
 .kw .kt{color:var(--txt)}.kw .kv{font-family:ui-monospace,Menlo,monospace;color:var(--accent);font-size:11px}
 .kbar{height:8px;border-radius:5px;background:#221525;overflow:hidden}
 .kbar i{display:block;height:100%;border-radius:5px;background:linear-gradient(90deg,var(--accent),#f9a8d4);transition:width .35s cubic-bezier(.22,.61,.36,1)}
 .empty{color:var(--dim);font-size:12.5px;font-style:italic}
 /* classifier */
 .clf{padding:22px}
 .clfhead{display:grid;grid-template-columns:150px 1fr;gap:22px;align-items:center}
 @media(max-width:560px){.clfhead{grid-template-columns:1fr}}
 .cdial{position:relative;width:150px;height:150px;margin:0 auto}
 .cdial .cp{position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center}
 .cdial .cp b{font-size:34px;font-weight:780;font-variant-numeric:tabular-nums;letter-spacing:-.02em}
 .cdial .cp s{text-decoration:none;color:var(--dim);font-size:10px;text-transform:uppercase;letter-spacing:.08em;margin-top:1px}
 .cverdict{font-size:15px;font-weight:680;margin-bottom:6px}
 .cbar{height:10px;border-radius:6px;background:#221525;position:relative;overflow:hidden;margin:10px 0}
 .cbar i{position:absolute;top:0;left:0;height:100%;border-radius:6px;transition:width .4s cubic-bezier(.22,.61,.36,1),background .3s}
 .cnote{color:var(--mut);font-size:12.5px;line-height:1.6}
 .cnote code{background:#221525;color:var(--accent);padding:1px 6px;border-radius:5px;font-size:11.5px}
 .tokrow{display:flex;flex-wrap:wrap;gap:5px;margin-top:12px}
 .tok{font-size:11px;padding:3px 9px;border-radius:999px;font-family:ui-monospace,Menlo,monospace}
 .tok.b{background:rgba(251,113,133,.16);color:#fb9db0}
 .tok.n{background:rgba(52,211,153,.14);color:#6ee7b7}
 .foot{margin-top:36px;color:var(--dim);font-size:12.5px;border-top:1px solid var(--line);padding-top:18px}
 .foot b{color:var(--mut)}
</style></head><body><div class="wrap">
 <span class="eyebrow"><span class="d"></span>Live NLP · scored in your browser</span>
 <h1>Text <span>Lab</span></h1>
 <p class="lede">Type or paste anything and watch four from-scratch NLP models respond on every keystroke: a <b>TextRank</b> extractive summarizer, a lexicon <b>sentiment</b> gauge, live <b>TF-IDF keywords</b>, and a logistic-regression <b>clickbait classifier</b> trained on __NTRAIN__ headlines. All pure client-side — the exact engine, re-implemented in JavaScript.</p>
 <div class="stat-row">
   <div class="stat"><b>__ACC__%</b><s>classifier accuracy</s></div>
   <div class="stat"><b>__AUC__</b><s>ROC AUC · held out</s></div>
   <div class="stat"><b>__VOCAB__</b><s>learned tf-idf features</s></div>
   <div class="stat"><b>0</b><s>libraries · 0 servers</s></div>
 </div>

 <div class="lab">
   <div class="card editor">
     <div class="h2">Your text <span class="hint">edit freely — everything recomputes</span></div>
     <div class="chips" id="chips"></div>
     <textarea id="ta" spellcheck="false"></textarea>
     <div class="meta"><span><b id="mWords">0</b> words</span><span><b id="mSent">0</b> sentences</span><span><b id="mChars">0</b> chars</span></div>
   </div>

   <div class="right">
     <div class="card summary">
       <div class="h2">Extractive summary <span class="hint">TextRank centrality · top sentences lit</span></div>
       <div class="readout" id="readout"></div>
       <div class="comp" id="comp"></div>
     </div>

     <div class="duo">
       <div class="card pad">
         <div class="h2">Sentiment</div>
         <div class="gwrap">
           <div class="gauge">
             <svg viewBox="0 0 180 104">
               <path d="M12 96 A78 78 0 0 1 168 96" fill="none" stroke="#221525" stroke-width="13" stroke-linecap="round"/>
               <path id="gArc" d="M12 96 A78 78 0 0 1 168 96" fill="none" stroke="var(--accent)" stroke-width="13" stroke-linecap="round"/>
               <line id="gNeedle" x1="90" y1="96" x2="90" y2="30" stroke="var(--txt)" stroke-width="2.5" stroke-linecap="round"/>
               <circle cx="90" cy="96" r="5" fill="var(--txt)"/>
             </svg>
           </div>
           <div class="glabel"><b id="gVal">0.00</b></div>
           <div class="gtag" id="gTag">neutral</div>
           <div class="gsub" id="gSub"></div>
         </div>
       </div>

       <div class="card pad">
         <div class="h2">Top keywords <span class="hint">tf-idf</span></div>
         <div id="kw"></div>
       </div>
     </div>

     <div class="card clf">
       <div class="h2">Clickbait / fake-headline classifier <span class="hint">logistic regression</span></div>
       <div class="clfhead">
         <div class="cdial">
           <svg viewBox="0 0 150 150"><circle cx="75" cy="75" r="60" fill="none" stroke="#221525" stroke-width="12"/>
             <circle id="cArc" cx="75" cy="75" r="60" fill="none" stroke="var(--accent)" stroke-width="12"
               stroke-linecap="round" transform="rotate(-90 75 75)" stroke-dasharray="377" stroke-dashoffset="377"/></svg>
           <div class="cp"><b id="cPct">0%</b><s>clickbait</s></div>
         </div>
         <div>
           <div class="cverdict" id="cVerdict">–</div>
           <div class="cbar"><i id="cBar"></i></div>
           <div class="cnote" id="cNote"></div>
           <div class="tokrow" id="cToks"></div>
         </div>
       </div>
     </div>
   </div>
 </div>

 <div class="foot">Every score is the real toolkit engine. The classifier's <b>vocabulary, idf, and coefficients</b> are trained once by <b>classifier.py</b> and exported to JSON; the summarizer, sentiment lexicon, and tf-idf keyword math are re-implemented verbatim in JavaScript and run on your input — no server, no libraries.</div>
</div>
<script>
const M=__DATA__;
const STOP=new Set(M.stopwords), LEX=M.lexicon, NEG=new Set(M.negations), INT=M.intensifiers;
const V=M.clf.vocab, IDF=M.clf.idf, W=M.clf.w, B=M.clf.b;

/* ---------- engine primitives, ported 1:1 from nlp_core.py ---------- */
const WORD_RE=/[a-z0-9']+/g;
function tokenize(text,dropStop=true){
  const toks=(text.toLowerCase().match(WORD_RE)||[]);
  return dropStop? toks.filter(t=>!STOP.has(t)&&t.length>1) : toks;
}
function splitSentences(text){
  text=text.replace(/\s+/g,' ').trim();
  if(!text) return [];
  const parts=text.split(/(?<=[.!?])\s+(?=[A-Z0-9"'])/);
  return parts.map(p=>p.trim()).filter(Boolean);
}
function termFreq(toks){
  const n=toks.length; if(!n) return {};
  const c={}; toks.forEach(w=>c[w]=(c[w]||0)+1);
  const out={}; for(const w in c) out[w]=c[w]/n; return out;
}
function inverseDocFreq(docsToks){
  const N=docsToks.length, df={};
  docsToks.forEach(toks=>{new Set(toks).forEach(w=>df[w]=(df[w]||0)+1);});
  const out={}; for(const w in df) out[w]=Math.log((1+N)/(1+df[w]))+1.0; return out;
}
function tfidfVector(toks,idf){
  const tf=termFreq(toks), vec={}; let norm=0;
  for(const w in tf){const v=tf[w]*(idf[w]||0); vec[w]=v; norm+=v*v;}
  norm=Math.sqrt(norm);
  if(norm>0) for(const w in vec) vec[w]/=norm;
  return vec;
}
function cosine(a,b){
  let ka=Object.keys(a),kb=Object.keys(b);
  if(!ka.length||!kb.length) return 0;
  if(ka.length>kb.length){const t=a;a=b;b=t;ka=Object.keys(a);}
  let dot=0,na=0,nb=0;
  for(const w in a){dot+=a[w]*(b[w]||0); na+=a[w]*a[w];}
  for(const w in b){nb+=b[w]*b[w];}
  if(na===0||nb===0) return 0;
  return dot/(Math.sqrt(na)*Math.sqrt(nb));
}
function sigmoid(z){ if(z>=0) return 1/(1+Math.exp(-z)); const e=Math.exp(z); return e/(1+e); }

/* ---------- summarizer.py: pagerank + summarize ---------- */
function pagerank(matrix,damping=0.85,iters=60,tol=1e-6){
  const n=matrix.length; if(!n) return [];
  const col=[]; for(let c=0;c<n;c++){let s=0;for(let r=0;r<n;r++)s+=matrix[r][c];col.push(s);}
  let scores=new Array(n).fill(1/n);
  for(let it=0;it<iters;it++){
    const nw=new Array(n).fill((1-damping)/n);
    for(let c=0;c<n;c++){
      if(col[c]===0){for(let r=0;r<n;r++) nw[r]+=damping*scores[c]/n; continue;}
      for(let r=0;r<n;r++){ if(matrix[r][c]!==0) nw[r]+=damping*scores[c]*matrix[r][c]/col[c]; }
    }
    let delta=0; for(let i=0;i<n;i++) delta+=Math.abs(nw[i]-scores[i]);
    scores=nw; if(delta<tol) break;
  }
  return scores;
}
function summarize(text,k=3,simThreshold=0.06){
  const sentences=splitSentences(text), n=sentences.length;
  if(!n) return {sentences:[],scores:[],chosen:new Set(),compression:0,origChars:0,sumChars:0};
  const toks=sentences.map(s=>tokenize(s));
  const idf=inverseDocFreq(toks);
  const vecs=toks.map(t=>tfidfVector(t,idf));
  const matrix=Array.from({length:n},()=>new Array(n).fill(0));
  for(let i=0;i<n;i++) for(let j=i+1;j<n;j++){
    const sim=cosine(vecs[i],vecs[j]);
    if(sim>=simThreshold){matrix[i][j]=sim;matrix[j][i]=sim;}
  }
  const scores=pagerank(matrix);
  const kk=Math.max(1,Math.min(k,n));
  const order=[...Array(n).keys()].sort((a,b)=>scores[b]-scores[a]);
  const chosen=new Set(order.slice(0,kk));
  const origChars=sentences.reduce((a,s)=>a+s.length,0);
  const sumChars=[...chosen].reduce((a,i)=>a+sentences[i].length,0)+Math.max(0,chosen.size-1);
  return {sentences,scores,chosen,compression:origChars?sumChars/origChars:0,origChars,sumChars};
}

/* ---------- sentiment.py: score_text ---------- */
const SWORD_RE=/[a-z']+/g;
function sentiment(text){
  const words=(text.toLowerCase().match(SWORD_RE)||[]);
  const contribs=[]; let pos=0,neg=0;
  for(let i=0;i<words.length;i++){
    const w=words[i];
    if(w in LEX){
      const pol=LEX[w]; let mult=1.0,negate=false;
      for(const back of [1,2]){ if(i-back>=0){const prev=words[i-back];
        if(NEG.has(prev)) negate=true; if(prev in INT) mult*=INT[prev];}}
      let val=pol*mult; if(negate) val=-val*0.9;
      contribs.push([w,val]); if(val>=0) pos++; else neg++;
    }
  }
  let raw=contribs.length? contribs.reduce((a,c)=>a+c[1],0)/contribs.length : 0;
  const compound=Math.max(-1,Math.min(1,raw));
  const label=compound>0.05?'positive':compound<-0.05?'negative':'neutral';
  return {compound,label,pos,neg,contribs,n:words.length};
}

/* ---------- keywords.py: extract_keywords (idf over sentences) ---------- */
function keywords(text,topK=7){
  const sentences=splitSentences(text);
  const docs = sentences.length? sentences : [text];
  const idf=inverseDocFreq(docs.map(s=>tokenize(s)));
  const tf=termFreq(tokenize(text));
  const scored=Object.keys(tf).map(w=>[w, tf[w]*(idf[w]||0)]);
  scored.sort((a,b)=>b[1]-a[1]);
  return scored.slice(0,topK);
}

/* ---------- classifier.py: TfidfVectorizer.transform + predict_proba ---------- */
function classify(text){
  const tf=termFreq(tokenize(text));
  const present=[]; let norm=0;
  for(const w in tf){ const j=V[w];
    if(j!==undefined){ const val=tf[w]*IDF[j]; present.push([j,val]); norm+=val*val; } }
  norm=Math.sqrt(norm);
  let z=B;
  if(norm>0) for(const [j,val] of present) z+=W[j]*(val/norm);
  return {p:sigmoid(z), hits:present.length};
}

/* =================== rendering =================== */
const $=id=>document.getElementById(id);
const ta=$('ta');

function esc(s){return s.replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));}

function paint(){
  const text=ta.value;
  // meta
  const wc=(text.toLowerCase().match(WORD_RE)||[]).length;
  const summ=summarize(text,3);
  $('mWords').textContent=wc;
  $('mSent').textContent=summ.sentences.length;
  $('mChars').textContent=text.length;

  // summary readout — shade every sentence by centrality, light up the picks
  if(!summ.sentences.length){
    $('readout').innerHTML='<span class="empty">Start typing to see the summary…</span>';
    $('comp').textContent='';
  } else {
    const mx=Math.max(...summ.scores,1e-9);
    $('readout').innerHTML=summ.sentences.map((s,i)=>{
      const pick=summ.chosen.has(i);
      const a=pick?0:(0.12+0.30*(summ.scores[i]/mx)); // faint shade for the rest
      const style=pick?'':`background:rgba(244,114,182,${a.toFixed(3)})`;
      return `<span class="s ${pick?'pick':''}" style="${style}" title="centrality ${summ.scores[i].toFixed(3)}">${esc(s)}</span>`;
    }).join(' ');
    $('comp').innerHTML=`Kept <b>${summ.chosen.size}</b> of <b>${summ.sentences.length}</b> sentences · compression <b>${(summ.compression*100).toFixed(0)}%</b>`;
  }

  // sentiment gauge
  const sen=sentiment(text);
  const c=sen.compound;
  $('gVal').textContent=(c>=0?'+':'')+c.toFixed(2);
  const col=c>0.05?'#34d399':c<-0.05?'#fb7185':'#b39aac';
  // needle: -1 -> 180deg (left), +1 -> 0deg (right)
  const ang=(-c*90); // degrees from vertical
  const rad=(ang-0)*Math.PI/180;
  const nx=90+Math.sin(rad)*62, ny=96-Math.cos(rad)*62;
  $('gNeedle').setAttribute('x2',nx.toFixed(1)); $('gNeedle').setAttribute('y2',ny.toFixed(1));
  $('gNeedle').setAttribute('stroke',col);
  // arc fill proportional to |c| on the correct side
  const gArc=$('gArc'); const L=245; // approx path length
  gArc.style.strokeDasharray=L; gArc.style.strokeDashoffset=L*(1-Math.abs(c));
  gArc.setAttribute('stroke',col);
  const tag=$('gTag'); tag.textContent=sen.label; tag.style.background=col+'22'; tag.style.color=col;
  $('gSub').textContent=sen.contribs.length? `${sen.pos} positive · ${sen.neg} negative cue${(sen.pos+sen.neg)!==1?'s':''}` : 'no polarity words found';

  // keywords
  const kws=keywords(text,7).filter(k=>k[1]>0);
  if(!kws.length){ $('kw').innerHTML='<div class="empty">No keywords yet.</div>'; }
  else{
    const mk=kws[0][1]||1;
    $('kw').innerHTML=kws.map(([w,v])=>
      `<div class="kw"><div class="kl"><span class="kt">${esc(w)}</span><span class="kv">${v.toFixed(3)}</span></div>
       <div class="kbar"><i style="width:${(v/mk*100).toFixed(1)}%"></i></div></div>`).join('');
  }

  // classifier
  const cl=classify(text);
  const p=cl.p;
  $('cPct').textContent=Math.round(p*100)+'%';
  const cArc=$('cArc'); cArc.style.strokeDashoffset=377*(1-p);
  const ccol=p>=0.6?'#fb7185':p>=0.4?'#fbbf24':'#34d399';
  cArc.setAttribute('stroke',ccol);
  $('cBar').style.width=(p*100)+'%'; $('cBar').style.background=ccol;
  const verd=$('cVerdict');
  verd.textContent=p>=0.6?'Likely clickbait':p>=0.4?'Borderline / mixed signals':'Reads as straight news';
  verd.style.color=ccol;
  const conf=Math.round(Math.abs(p-0.5)*200);
  $('cNote').innerHTML= cl.hits===0
    ? 'No in-vocabulary tokens yet — the model falls back to its bias <code>b='+B.toFixed(2)+'</code>.'
    : `Confidence <code>${conf}%</code> · scored <code>${cl.hits}</code> known token${cl.hits!==1?'s':''} through the tf-idf → logistic pipeline.`;
  // which learned tokens are present in the text
  const toksIn=new Set(tokenize(text));
  const bait=M.clf.top_bait.filter(w=>toksIn.has(w)).slice(0,6);
  const news=M.clf.top_news.filter(w=>toksIn.has(w)).slice(0,6);
  let th='';
  bait.forEach(w=>th+=`<span class="tok b">+ ${esc(w)}</span>`);
  news.forEach(w=>th+=`<span class="tok n">− ${esc(w)}</span>`);
  $('cToks').innerHTML=th|| '<span class="empty" style="font-size:11px">no strongly-weighted tokens present</span>';
}

// chips
const chipHost=$('chips');
M.samples.forEach((s,i)=>{
  const b=document.createElement('button'); b.className='chip'; b.textContent=s.name;
  b.addEventListener('click',()=>{ ta.value=s.text;
    chipHost.querySelectorAll('.chip').forEach(x=>x.classList.remove('on')); b.classList.add('on'); paint(); });
  chipHost.appendChild(b);
});
ta.addEventListener('input',()=>{ chipHost.querySelectorAll('.chip').forEach(x=>x.classList.remove('on')); paint(); });

// boot
const def=__DEFAULT__;
ta.value=M.samples[def].text;
chipHost.children[def].classList.add('on');
paint();
</script>
</body></html>"""


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    p = render(os.path.join(here, "reports", "index.html"))
    print(f"wrote interactive demo -> {p} ({os.path.getsize(p)} bytes)")
