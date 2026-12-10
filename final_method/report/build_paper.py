"""Build the AVITO short paper PDF (A4) with reportlab. Numbers come from avito_report.json where possible."""
import json
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, KeepTogether
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

pdfmetrics.registerFont(TTFont('DV', '/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf'))
pdfmetrics.registerFont(TTFont('DVB', '/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf'))
pdfmetrics.registerFont(TTFont('DVI', '/usr/share/fonts/truetype/dejavu/DejaVuSerif-Italic.ttf'))
pdfmetrics.registerFont(TTFont('DVM', '/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf'))
from reportlab.pdfbase.pdfmetrics import registerFontFamily
registerFontFamily('DV', normal='DV', bold='DVB', italic='DVI', boldItalic='DVB')

R = json.load(open('/home/claude/work/final/outputs/avito/avito_report.json'))
S, Dd = R['scores'], R['diffs']
f5 = lambda x: f'{x:.5f}'
f4 = lambda x: f'{x:.4f}'
sg = lambda x: f'{x:+.4f}'


def diff(key):
    d = Dd[key]
    pt = 'p < 0.001' if d['p_sign'] < 0.001 else f"p = {d['p_sign']:.3f}"
    return f"{sg(d['diff'])} [{sg(d['ci'][0])}; {sg(d['ci'][1])}], {d['better']} better / {d['worse']} worse, sign-test {pt}"


ss = getSampleStyleSheet()
body = ParagraphStyle('b', parent=ss['Normal'], fontName='DV', fontSize=10.5, leading=14, spaceAfter=5)
small = ParagraphStyle('s', parent=body, fontSize=9.5, leading=12)
cell = ParagraphStyle('c', parent=body, fontSize=9, leading=11, spaceAfter=0)
cellb = ParagraphStyle('cb', parent=cell, fontName='DVB')
h1 = ParagraphStyle('h1', parent=body, fontName='DVB', fontSize=12.5, leading=16, spaceBefore=8, spaceAfter=4, keepWithNext=1)
h2 = ParagraphStyle('h2', parent=body, fontName='DVB', fontSize=10.5, leading=14, spaceBefore=4, spaceAfter=2, keepWithNext=1)
title = ParagraphStyle('t', parent=body, fontName='DVB', fontSize=15, leading=19, spaceAfter=4)
mono = ParagraphStyle('m', parent=body, fontName='DVM', fontSize=8.3, leading=10.5, leftIndent=8, spaceAfter=6)

story = []
P = lambda t, st=body: story.append(Paragraph(t, st))


def table(rows, widths, bold_first=True, bold_rows=()):
    data = []
    for i, r in enumerate(rows):
        st = cellb if (i == 0 and bold_first) or i in bold_rows else cell
        data.append([Paragraph(str(x), st) for x in r])
    t = Table(data, colWidths=[w * cm for w in widths], repeatRows=1)
    t.setStyle(TableStyle([('LINEABOVE', (0, 0), (-1, 0), 0.8, colors.black),
                           ('LINEBELOW', (0, 0), (-1, 0), 0.5, colors.black),
                           ('LINEBELOW', (0, -1), (-1, -1), 0.8, colors.black),
                           ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                           ('TOPPADDING', (0, 0), (-1, -1), 2), ('BOTTOMPADDING', (0, 0), (-1, -1), 2)]))
    story.append(t)
    story.append(Spacer(1, 6))


P('Sparse Signals — FAR-Trans Final Report (AVITO): LLM Information for Asset Recommendation', title)
P('Maria Kodzaeva, Zlata Kranina, Vladislav Kutranov — team Sparse Signals, LLM4Rec, HSE University, 10 December 2026.', small)

P('Abstract', h1)
P(f"On the 1,000 official AVITO users our submitted method <b>gbm_qwen_asset_encoder</b> reaches nDCG@10 = "
  f"<b>{f5(S['final']['all'])}</b> ({f4(S['final']['buyers'])} on the 149 users with purchases). It beats the supplied "
  f"LLM Encoder ({f5(S['latest_llm_encoder_fill']['all'])}) by {sg(Dd['final - latest_llm_encoder_fill']['diff'])} "
  f"(95% CI [{sg(Dd['final - latest_llm_encoder_fill']['ci'][0])}; {sg(Dd['final - latest_llm_encoder_fill']['ci'][1])}]) and Latest Buy "
  f"({f5(S['latest_buy']['all'])}) by {sg(Dd['final - latest_buy']['diff'])}. The method is a LightGBM lambdarank reranker over "
  "past-only behaviour features plus three similarity features from a Qwen3-4B-Instruct-2507 encoder of asset descriptions "
  "(LLM role: Encoder). Against matched controls the LLM part adds nothing measurable: the same reranker with TF-IDF of the "
  f"same text scores {f5(S['ctrl_tfidf']['all'])}, without text {f5(S['no_text']['all'])}; the course LLM Ranker scores "
  f"{f5(S['llmrank']['all'])}. Across the team's studies, "
  "including a final test of LLM interpretation of client behaviour and of news, no LLM component beat its control. "
  "We report a positive result for the method and a negative one for the LLM component.")

P('1. Research question and prior work', h1)
P("<b>Team question.</b> For repeat-allowed top-10 recommendation on FAR-Trans, does LLM-derived information — about assets, "
  "a client's history or external news — add nDCG@10 beyond a matched control that receives the same information?")
P("<b>Question of the submitted method.</b> For warm clients at the 1 September 2021 cutoff, do similarity features from a "
  "zero-shot LLM encoder of asset descriptions improve a learned reranker of past-only behaviour features over (a) the same "
  "reranker with TF-IDF of the same text, (b) the same reranker without text, and (c) the supplied baselines, including the "
  "course LLM Encoder?")
P("<b>Closest prior work.</b> FAR-Trans [1] shows that repeat purchases dominate; Latest Buy is the strongest classical "
  f"baseline on the AVITO cohort ({f5(S['latest_buy']['all'])}). LLM-Rec [2] enriches item text with an LLM; the course LLM "
  f"Encoder adapts it and on AVITO stays at the level of its no-LLM fill ({f5(S['latest_llm_encoder_fill']['all'])} against "
  f"{f5(S['latest_original_text_fill']['all'])}). LLMRank [3] ranks fixed candidates zero-shot; the course LLM Ranker adapts it and "
  f"scores {f5(S['llmrank']['all'])}, at the level of its own candidate order ({f5(S['candidate_order_first10']['all'])}). We change where the LLM acts: its "
  "hidden states enter a learned reranker [4] as features rather than producing text or an order, and every LLM part is "
  "compared with a matched control. We do not claim a new architecture.")

P('2. Method and protocol', h1)
P("Method name in the prediction file: <b>gbm_qwen_asset_encoder</b>. The LLM is used only offline, to encode asset "
  "descriptions; it generates no text at recommendation time.")
for t in [
    "<b>Protocol.</b> Starter row policy: exact duplicates and negative transaction IDs removed; 785 eligible assets with as-of "
    "metadata and a positive close price before the cutoff; targets are eligible Buy rows in [1 September, 31 October 2021), "
    "repeats included; mean nDCG@10 over all 1,000 users, empty truth counted as zero.",
    "<b>Candidates.</b> All assets the client bought plus the top 20 new assets from six generators (co-purchase, popularity, "
    "CBF); at least 45 per AVITO user.",
    "<b>Features (59).</b> 56 behaviour features (spend share, recency, decayed frequency, sales, co-purchase, popularity, client "
    "profile) and 3 LLM features. Qwen3-4B-Instruct-2507 (revision cdbee75f, fp16) encodes 833 as-of asset-description texts "
    "once (mean of last hidden states, 2,560 dimensions; vectors centred on the assets eligible at the cutoff). The features are "
    "cosines of a candidate to the client's count-weighted profile, recency-weighted profile and nearest own asset. The LLM "
    "never sees client data. Matched control: the same three features from TF-IDF of the identical text.",
    "<b>Reranker.</b> LightGBM lambdarank (300 trees, 63 leaves, learning rate 0.06, seed 0, deterministic), trained on 66 "
    "cutoffs every 14 days from 1 January 2019 whose 60-day label windows close before 1 September 2021.",
]:
    P('• ' + t)
P("The configuration was frozen on 4 December 2026 on development cutoffs (1 March – 1 July 2021). A leakage test rebuilds all "
  "features after deleting every row on or after the cutoff and finds them identical. For AVITO the frozen model was run once "
  "on the 1,000 users of the package's users.txt (SHA-256 matches protocol.json); only the user list changed. "
  "Invalid outputs 0, fallbacks 0.")

P('3. Results and ablation', h1)
P('3.1 Official AVITO results (1,000 users, 149 with purchases)', h2)
rows = [['Method', 'nDCG@10, all 1,000', '149 with purchases']]
for k, n in [('final', '<b>Submitted: reranker + Qwen encoder</b>'), ('ctrl_tfidf', 'Report-only control: reranker + TF-IDF'),
             ('no_text', 'Report-only ablation: reranker, no text'), ('latest_buy', 'Latest Buy'),
             ('latest_original_text_fill', 'Course: Latest Buy + original-text fill (no-LLM control of the Encoder)'),
             ('latest_llm_encoder_fill', 'Course LLM Encoder (performance target)'), ('latest_buy_or_sell', 'Latest Buy or Sell'),
             ('cbf', 'CBF'), ('popularity', 'Popularity')]:
    rows.append([n, f5(S[k]['all']), f4(S[k]['buyers'])])
rows.append(['Course LLM Ranker (Qwen3-1.7B, 50 CBF candidates; 278 fallbacks served)', f5(S['llmrank']['all']), f4(S['llmrank']['buyers'])])
rows.append(['Ranker control: original order of the same candidates', f5(S['candidate_order_first10']['all']), f4(S['candidate_order_first10']['buyers'])])
table(rows, [9.6, 3.6, 3.2], bold_rows=(1,))
P("Submitted scores were produced by avito_final_evaluate.py (all-user nDCG@10 0.07152711071203341). Course baselines were "
  "rerun with the package commands and reproduce reference_metrics/encoder.json. Paired differences over the 1,000 users "
  "(Poisson bootstrap over buyers, 10,000 draws, seed 0):")
for k, n in [('final - latest_llm_encoder_fill', 'submitted − course LLM Encoder'), ('final - latest_buy', 'submitted − Latest Buy'),
             ('final - no_text', 'ablation: submitted − reranker without text'), ('final - ctrl_tfidf', 'control: submitted − reranker with TF-IDF'),
             ('final - llmrank', 'submitted − course LLM Ranker'), ('llmrank - candidate_order_first10', 'course LLM Ranker − original order of its candidates')]:
    P('• ' + n + ': ' + diff(k), small)
P("The performance target is met: the submitted method beats the supplied Encoder with an interval above zero. The ablation "
  "shows where the gain comes from: removing the LLM features changes nothing measurable, and TF-IDF of the same text does at "
  "least as well. The gain over the baselines comes from the learned reranker. The course LLM Ranker stays far below Latest Buy "
  "and does not differ reliably from the original order of its own candidates.")

P('3.2 Development results (not official for AVITO)', h2)
P("<b>Development cutoffs.</b> On five cutoffs (1 March – 1 July 2021, 8,352–10,655 warm clients each) the reranker beat Latest "
  "Buy every time (+0.0029 to +0.0091, all intervals above zero); pooled, Qwen − TF-IDF was +0.0003 [−0.0001; +0.0007]. The "
  "reranker mostly uses spend share (45% of split gain), co-purchase × popularity (11%), decayed frequency and recency.")
P("<b>FKN cohort (500 other users, same cutoff).</b> This set has no users in common with AVITO; we use it as a held-out "
  "development cohort. The submitted method scored 0.0726 (Latest Buy 0.0642); TF-IDF control 0.0730; no text 0.0731.")
P("<b>Final LLM study on the FKN cohort.</b> Our original hypothesis was that an LLM can interpret client behaviour. On top of "
  "the reranker with 12 client-position features (M, 0.0748), Qwen3-4B read each client's trade history and named likely "
  "re-buys, and separately labelled news events, GDELT tone and coverage, and the 'attention' of an asset. To protect the main "
  "ranker these signals could only reorder slots inside the top-10 (own assets or new assets). Each variant had a placebo "
  "control (the same signal shuffled across clients or assets) and, where possible, a same-information non-LLM control "
  "(keyword dictionary, rule).")
rows = [['Variant (FKN cohort, 500 users)', 'nDCG@10', 'Δ vs M, 95% CI', 'Δ vs placebo']]
rows += [['M: reranker + client-position features (no LLM)', '0.0748', '—', '—'],
         ['LLM interpretation of all clients', '0.0745', '−0.0003 [−0.0031; +0.0025]', '−0.0003'],
         ['LLM only where the reranker is uncertain', '0.0747', '−0.0001 [−0.0016; +0.0016]', '−0.0002'],
         ['Client interpretation + news', '0.0737', '−0.0011 [−0.0041; +0.0018]', '−0.0005'],
         ['Qwen asset attention score', '0.0745', '−0.0002 [−0.0017; +0.0014]', '+0.0006 [−0.0000; +0.0018]'],
         ['News inserted without slot protection', '0.0724', '−0.0023 [−0.0061; +0.0011]', '+0.0016']]
table(rows, [7.0, 1.7, 4.6, 3.4])
P("None of the LLM variants beat M or its placebo. Unprotected news hurt; slot protection removed the harm but added no gain.")

P('4. Failure case and limitations', h1)
P("<b>Failure case (official AVITO set).</b> Client 58EB1AA89CA9AD86BB28 bought the corporate bond PRODEA R.E.I.C. "
  "(GRC5091217D9) on 16 July 2021, 47 days before the cutoff — the most recent purchase — and bought it again on 15 September. "
  "Latest Buy ranks it first (nDCG@10 = 0.613); our reranker ranks it 19th of 69 candidates and scores 0. At the top it puts "
  "the stock HELLENiQ ENERGY, bought twice, last 307 days earlier, an asset others re-buy often (repeat rate 2.6 against 1.0 "
  "for the bond). The model learned that corporate bonds are rarely re-bought and let that population pattern override this "
  "client's recency. The client's second purchase, the fund LU0995120242, was not among the candidates at all: a recall "
  "failure no ranker can fix. This is the largest loss to Latest Buy on the AVITO set. In the next two the client re-bought a stock that the reranker placed 11th and 2nd, behind own assets with more past purchases or a larger spend share: the model trusts portfolio weight and purchase counts more than the timing of the last buy.")
P('Limitations', h2)
for t in [
    "The LLM is not the source of the gain: no reliable improvement or deterioration from the LLM features was detected on the "
    "development cutoffs, the FKN cohort or the AVITO set.",
    "Course LLM Ranker: run with the supplied ranker.py (Qwen3-1.7B, revision 70d244cc, bfloat16, greedy, no thinking) on an "
    "NVIDIA RTX 3080 Ti, 1,620 s for 1,000 users. 278 of 1,000 outputs were invalid (235 named an ISIN outside the candidate "
    "set, 28 repeated an ISIN, 6 did not return ten ISINs, 9 prompts exceeded the 8,192-token context) and were served by the script's fallback, as the instructions require. "
    "A first attempt on an Apple M3 Pro (18 GB) did not finish: off CUDA the script loads the model in float32 and the process swapped.",
    "Small sample: 149 buyers among 1,000 users; one user moves the mean by up to 0.001. Only 15 buyers were in the 'uncertain' "
    "group of the FKN study.",
    "Environment: the AVITO run used Python 3.13.18, LightGBM 4.7.0, NumPy 2.5.3, pandas 3.0.5 on x86_64 Linux. Re-running the "
    "FKN predictions in this environment changed the top-10 of 19 of 500 users (0.07247 against 0.07265), most likely from "
    "floating-point order in the similarity features (the frozen run used NumPy 2.2.6, pandas 2.3.3).",
    "Recall ceiling: candidates hold only 63–76% of purchases of new assets on development cutoffs.",
    "One encoder setting: a general instruction model, mean pooling, thin metadata text; no finance-specific or trained encoder.",
]:
    P('• ' + t)

P('5. Reproduction and contributions', h1)
rows = [['Item', 'Value'],
        ['Prediction file', 'predictions.csv, 10,000 rows, method gbm_qwen_asset_encoder, SHA-256 e184e5d7356e936c5de81284c17213a5d48d34936e4e479db97139a58e95ec2f; evaluator 0.07152711071203341'],
        ['Code', 'Team repository github.com/zkranina-sys/sparse-signals-far-trans, folder final/ (branch main; index in FINAL_DEFENCE.md). Mirror: github.com/elebrane/ML-RS-Project-vladislav-kutranov, folder final_method/.'],
        ['Models', 'Qwen/Qwen3-4B-Instruct-2507, revision cdbee75f17c01a7cc42f958dc650907174af0554, fp16, offline only; LightGBM 4.7.0, seed 0, deterministic'],
        ['Fallback policy and counts', 'Submitted method: none needed, no LLM call at serving time; invalid outputs 0, fallbacks 0. Course LLM Ranker reference: --on-invalid fallback, 278 invalid outputs and 278 fallbacks of 1,000'],
        ['Time', 'Generation for 1,000 users 6.8 s (4-core cloud VM); training 58 s; asset encoding 159 s once (Apple M3 Pro)']]
table(rows, [3.6, 12.8])
P('python3 run_avito.py final      # outputs/avito/predictions.csv; checks hashes of frozen files<br/>'
  'python3 ../FAR_Trans_AVITO_Final/avito_final_evaluate.py --data-dir "../Data FAR-Trans" \\<br/>'
  '&nbsp;&nbsp;--predictions outputs/avito/predictions.csv', mono)
P("Retraining from scratch and the encoder run are described in final_method/README.md.", small)
G = 'https://github.com/'
rows = [['Member', 'Contribution', 'Evidence'],
        ['Vladislav Kutranov', 'Submitted method, frozen configuration, FKN and AVITO official runs; final LLM-interpretation and news study with placebo and same-information controls; news-ranker and prompt-rules studies; failure-case checks',
         f'{G}zkranina-sys/sparse-signals-far-trans/tree/main/final (final_config.json, outputs/avito/avito_report.json); mirror {G}elebrane/ML-RS-Project-vladislav-kutranov/tree/main/final_method; earlier team-repo commits b19d8b1, 6c6b682'],
        ['Zlata Kranina', 'Team theme and repository; attribute-inference study: prompts, Colab runs, keyword-rule ablation, prespecified bootstrap, missing-assets check; hand checks of 25 asset descriptions',
         f'{G}zkranina-sys/sparse-signals-far-trans, members/kranina/hw3 (ndcg_table.csv, bootstrap.json, manual_label_25.csv), commit 8c68e0f'],
        ['Maria Kodzaeva', 'Team interim report and its synthesis; common control and baseline accounting; history-weight study with attribute ablation; independent audit of saved metrics',
         f'{G}zkranina-sys/sparse-signals-far-trans, members/kodzaeva/hw3 (verify_saved_metrics.py, recheck_controls.py), commits fa1cdd2, 2bb76e6']]
table(rows, [3.0, 6.8, 6.6])
P("<b>AI use.</b> Claude (Kutranov), OpenCode/Codex agents (Kodzaeva) and an AI assistant (Kranina) wrote code and draft text; "
  "research decisions, approval of runs and hand checks were made by the students.", small)

P('References', h1)
for t in ["[1] Sanz-Cruzado, J., Droukas, N., McCreadie, R. FAR-Trans: An Investment Dataset for Financial Asset Recommendation. IJCAI-2024 Workshop on Recommender Systems in Finance. arXiv:2407.08692.",
          "[2] Lyu, H. et al. LLM-Rec: Personalized Recommendation via Prompting Large Language Models. Findings of NAACL 2024.",
          "[3] Hou, Y. et al. Large Language Models are Zero-Shot Rankers for Recommender Systems. ECIR 2024.",
          "[4] Ke, G. et al. LightGBM: A Highly Efficient Gradient Boosting Decision Tree. NeurIPS 2017.",
          "[5] Course materials: AVITO final package FAR_Trans_AVITO_Final_vF (protocol.json, users.txt, avito_final_evaluate.py, reference_metrics/), FAR-Trans starter and LLM baselines."]:
    P(t, small)


def footer(c, d):
    c.setFont('DV', 8.5)
    c.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f'Page {d.page}')


doc = SimpleDocTemplate('/home/claude/work/paper/Sparse_Signals_AVITO_Final_Report_EN.pdf', pagesize=A4,
                        leftMargin=2.2 * cm, rightMargin=2.2 * cm, topMargin=2 * cm, bottomMargin=2 * cm,
                        title='Sparse Signals — FAR-Trans Final Report (AVITO)', author='Kodzaeva, Kranina, Kutranov')
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print('ok')
