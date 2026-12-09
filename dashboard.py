"""Read-only experiment dashboard. Run from the project root with Streamlit."""
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'data' / 'results'
STRATEGIES = ['fixed', 'section', 'semantic']
NAMES = dict(zip(STRATEGIES, ['Fixed-size', 'Section-aware', 'Semantic']))
COLORS = dict(zip(NAMES.values(), ['#64748b', '#2563eb', '#0d9488']))
METRICS = {'hit_rate_at_1':'Hit Rate@1', 'hit_rate_at_3':'Hit Rate@3', 'hit_rate_at_5':'Hit Rate@5', 'mrr_at_5':'MRR@5', 'mean_coverage_at_5':'Evidence coverage@5'}
DETAILS = {'hit_at_1':'Hit@1', 'hit_at_3':'Hit@3', 'hit_at_5':'Hit@5', 'reciprocal_rank':'Reciprocal rank', 'coverage_at_5':'Evidence coverage'}

st.set_page_config(page_title='RAG Evaluation Lab', page_icon='📊', layout='wide')
st.markdown('''<style>
.block-container {max-width: 1440px; padding-top: 2.4rem; padding-bottom: 3rem;}
[data-testid="stSidebar"] {background:#111c30;}
[data-testid="stSidebar"] h1,[data-testid="stSidebar"] h2,[data-testid="stSidebar"] h3,[data-testid="stSidebar"] p,[data-testid="stSidebar"] label,[data-testid="stSidebar"] span {color:#e2e8f0;}
[data-testid="stSidebar"] [data-baseweb="select"] span {color:#17233b;}
[data-testid="stSidebar"] button p {color:#17233b;}
[data-testid="stMetric"] {background:#ffffff;border:1px solid #e2e8f0;border-radius:12px;padding:18px;}
[data-testid="stMetricValue"] {font-size:2rem;font-weight:650;letter-spacing:-0.04em;}
h1,h2,h3 {letter-spacing:-0.035em;}
[data-testid="stCaptionContainer"] {color:#64748b;}
</style>''', unsafe_allow_html=True)


def read_json(path, default):
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        st.warning(f'Could not read {path.name}: {exc}')
        return default


def chart(df, x, y, color=None, **kwargs):
    fig = px.bar(df, x=x, y=y, color=color, color_discrete_map=COLORS,
                 category_orders={'Strategy': list(NAMES.values())}, **kwargs)
    fig.update_layout(template='plotly_white', font=dict(family='Arial', size=13, color='#334155'),
                      margin=dict(l=12,r=12,t=18,b=15), height=330,
                      legend_title_text='', paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                      legend=dict(orientation='h', y=1.12, x=0))
    fig.update_yaxes(gridcolor='#e2e8f0', zeroline=False)
    st.plotly_chart(fig, use_container_width=True, config={'displayModeBar':False})


def score_column(df, key):
    return pd.to_numeric(df.get(key, pd.Series(index=df.index, dtype=float)), errors='coerce')


def show_passages(record):
    for i, hit in enumerate(record.get('retrieved_chunks', []), 1):
        score = hit.get('score')
        suffix = f' · similarity {score:.3f}' if isinstance(score, (float,int)) else ''
        with st.expander(f"Rank {hit.get('rank', i)} · {hit.get('source', 'Unknown')}{suffix}"):
            st.caption(f"Chunk {hit.get('chunk_id', '—')} | Characters {hit.get('start', '—')}–{hit.get('end', '—')}")
            st.text(hit.get('text', ''))


with st.sidebar:
    st.title('RAG / LAB')
    st.caption('CS5130 · Research analytics')
    st.divider()
    dataset = st.radio('Experiment', ['final', 'pilot'], format_func=str.title)
    page = st.radio('Workspace', ['Overview', 'Generation', 'Evidence explorer', 'Configuration'])
    st.divider()
    st.button('Refresh results', use_container_width=True)
    st.caption('Read-only · Local experiment files')

summary = read_json(RESULTS / f'{dataset}_retrieval_summary.json', {})
retrieval = read_json(RESULTS / f'{dataset}_retrieval_results.json', [])
generation = read_json(RESULTS / f'{dataset}_generation_results.json', [])
question_path = ROOT / 'data' / ('final_evaluation_questions.jsonl' if dataset == 'final' else 'evaluation_questions.jsonl')
questions = {}
if question_path.exists():
    try:
        questions = {q['question_id']: q for q in map(json.loads, question_path.read_text(encoding='utf-8').splitlines())}
    except (OSError, ValueError, KeyError) as exc:
        st.warning(f'Could not load questions: {exc}')
expected = (sum(bool(q.get('generation_subset')) for q in questions.values()) if dataset == 'final' else len(questions)) * 3
if not questions:
    expected = 42 if dataset == 'final' else 9

gdf = pd.DataFrame(generation)
if not gdf.empty:
    gdf['Strategy'] = gdf['strategy'].map(NAMES)
    gdf['Correct'] = score_column(gdf, 'answer_correct')
    gdf['Grounded'] = score_column(gdf, 'answer_grounded')
    gdf['Latency (s)'] = score_column(gdf, 'generation_seconds')
    gdf['Abstained'] = gdf['generated_answer'].fillna('').str.strip().str.lower().str.rstrip('.') == 'insufficient evidence'

st.caption(f'RESEARCH / EVALUATION / {dataset.upper()}')
st.title({'Overview':'Retrieval performance','Generation':'Answer generation','Evidence explorer':'Evidence explorer','Configuration':'Experiment configuration'}[page])
st.caption('Comparing fixed-size, section-aware and semantic chunking on FastAPI documentation.')

if page == 'Overview':
    if not summary:
        st.info('No retrieval summary available for this experiment.')
    else:
        rows = [{'Strategy':NAMES.get(s,s), **summary[s]} for s in STRATEGIES if s in summary]
        df = pd.DataFrame(rows)
        a,b,c,d = st.columns(4)
        a.metric('Best Hit Rate@5', f"{df.hit_rate_at_5.max():.0%}")
        b.metric('Best MRR@5', f"{df.mrr_at_5.max():.4f}")
        c.metric('Best evidence coverage', f"{df.mean_coverage_at_5.max():.1%}")
        d.metric('Retrieval evaluations', f'{len(retrieval):,}')
        st.divider()
        left,right = st.columns([1.3,1])
        with left:
            st.subheader('Retrieval depth')
            long = df.melt(id_vars='Strategy', value_vars=list(METRICS)[:3], var_name='Metric', value_name='Score')
            long['Metric'] = long['Metric'].map(METRICS)
            chart(long, 'Metric', 'Score', 'Strategy', barmode='group', range_y=[0,1.05])
        with right:
            st.subheader('Ranking & coverage')
            long = df.melt(id_vars='Strategy', value_vars=list(METRICS)[3:], var_name='Metric', value_name='Score')
            long['Metric'] = long['Metric'].map(METRICS)
            chart(long, 'Metric', 'Score', 'Strategy', barmode='group', range_y=[0,1.05])
        st.subheader('Metric breakdown')
        st.dataframe(df.set_index('Strategy')[list(METRICS)].rename(columns=METRICS).style.format('{:.4f}'), use_container_width=True)
        st.caption('Hit Rate requires complete annotated evidence in one chunk. Coverage counts unique annotated characters across the top five chunks.')
        st.download_button('Export retrieval summary', df.to_csv(index=False), f'{dataset}_retrieval_summary.csv', 'text/csv')

elif page == 'Generation':
    st.progress(min(len(generation)/max(expected,1),1.0), text=f'{len(generation)} of {expected} planned generations recorded')
    if gdf.empty:
        st.info('No generation results yet. Refresh after the experiment saves its first answer.')
    else:
        a,b,c,d = st.columns(4)
        a.metric('Completed', len(gdf))
        b.metric('Mean latency', f"{gdf['Latency (s)'].mean():.1f} s")
        c.metric('Correctness reviewed', f"{gdf['Correct'].count()}/{len(gdf)}")
        d.metric('Groundedness reviewed', f"{gdf['Grounded'].count()}/{len(gdf)}")
        rows=[]
        for s in NAMES.values():
            part=gdf[gdf.Strategy==s]
            if part.empty: continue
            rows.append({'Strategy':s,'Completed':len(part),'Correctness reviewed':int(part.Correct.count()),
                         'Strict accuracy':part.Correct.dropna().eq(1).mean(), 'Mean correctness score':part.Correct.mean(),
                         'Groundedness reviewed':int(part.Grounded.count()),'Groundedness':part.Grounded.mean(),
                         'Abstention rate':part.Abstained.mean(),'Mean latency (s)':part['Latency (s)'].mean()})
        agg=pd.DataFrame(rows)
        st.subheader('Generation outcomes')
        st.dataframe(agg.set_index('Strategy').style.format({'Strict accuracy':'{:.1%}','Mean correctness score':'{:.2f}','Groundedness':'{:.1%}','Abstention rate':'{:.1%}','Mean latency (s)':'{:.1f}'}, na_rep='Pending'),use_container_width=True)
        st.caption('Accuracy and groundedness use reviewed answers only; missing scores are not counted as zero. Partial runs are not final comparisons.')
        left,right=st.columns(2)
        with left:
            st.subheader('Mean generation latency')
            chart(agg,'Strategy','Mean latency (s)','Strategy')
        with right:
            st.subheader('Strict answer accuracy')
            reviewed=agg.dropna(subset=['Strict accuracy'])
            if reviewed.empty: st.info('Awaiting manual correctness review.')
            else: chart(reviewed,'Strategy','Strict accuracy','Strategy',range_y=[0,1.05])
        st.subheader('Recorded answers')
        cols=['Strategy','question_id','generated_answer','Correct','Grounded','Latency (s)']
        st.dataframe(gdf[cols], use_container_width=True, hide_index=True)
        st.download_button('Export generation records',gdf[cols].to_csv(index=False),f'{dataset}_generation.csv','text/csv')

elif page == 'Evidence explorer':
    if not retrieval:
        st.info('No retrieval records available.')
    else:
        ids=list(dict.fromkeys(r['question_id'] for r in retrieval))
        qid=st.selectbox('Question',ids,format_func=lambda k:f"{k} · {questions.get(k,{}).get('question',next((r.get('question','') for r in retrieval if r['question_id']==k),''))}")
        q=questions.get(qid,{})
        st.subheader(q.get('question',next(r.get('question','') for r in retrieval if r['question_id']==qid)))
        if q:
            st.caption('Reference answer'); st.write(q.get('gold_answer',''))
            with st.expander('Annotated gold evidence'): st.text(q.get('gold_text',''))
        cols=st.columns(3)
        for col,s in zip(cols,STRATEGIES):
            with col:
                st.subheader(NAMES[s])
                rec=next((r for r in retrieval if r['question_id']==qid and r['strategy']==s),None)
                if rec is None: st.info('No retrieval record.'); continue
                st.metric('Evidence coverage',f"{rec['coverage_at_5']:.1%}")
                st.caption(f"Hit@5: {rec['hit_at_5']} · Reciprocal rank: {rec['reciprocal_rank']:.2f}")
                gen=next((r for r in generation if r['question_id']==qid and r['strategy']==s),None)
                if gen:
                    st.markdown('**Generated answer**'); st.write(gen.get('generated_answer',''))
                    st.caption(f"Correctness: {gen.get('answer_correct') if gen.get('answer_correct') is not None else 'Pending'} · Groundedness: {gen.get('answer_grounded') if gen.get('answer_grounded') is not None else 'Pending'}")
                else: st.caption('No generated answer recorded for this question.')
                show_passages(rec)
else:
    st.subheader('Study design')
    st.table(pd.DataFrame([('Corpus','7 FastAPI documentation pages'),('Embedding','BAAI/bge-small-en-v1.5 · 384 dimensions'),('Retrieval','Cosine similarity · top 5'),('Generator','Qwen 2.5 7B via Ollama'),('Generation settings','Temperature 0 · seed 42 · context 8192 · output cap 256'),('Fixed-size baseline','256 tokens · overlap 32'),('Dataset',f'{len(questions)} questions loaded'),('Generation plan',f'{expected} question-strategy combinations')],columns=['Parameter','Value']).set_index('Parameter'))
    st.caption('Configuration reflects the planned experiment. Verify actual index and model provenance before final reporting.')
    st.subheader('Interpretation notes')
    st.write('Equal top-k does not imply equal context length. Evidence coverage measures annotated spans, not every possible supporting passage. Generation scoring requires human review. One oversized semantic chunk was previously identified; final configuration verification is pending.')
    st.markdown('[Project repository](https://github.com/jmunen/cs5130-rag-chunking-evaluation)')
