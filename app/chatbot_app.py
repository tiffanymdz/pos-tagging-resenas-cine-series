import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from dash import Dash, html, dcc, Input, Output, State, no_update, ctx, ALL
from src.chatbot_engine import get_chatbot
app=Dash(__name__,title='Butaca | Tu crítico cinéfilo', assets_folder=str(Path(__file__).resolve().parent/'assets'))
SUGGESTIONS=['Recomiéndame una película de terror con buenas reseñas.','¿Qué destacan de las películas de drama?','¿Qué critican de las comedias?','Recomiéndame una película de acción bien valorada.']
def welcome():
    return html.Div([html.Div('✦',className='hero-icon'),html.Div('TU PRÓXIMA PELÍCULA EMPIEZA AQUÍ',className='eyebrow'),html.H2(['El cine, desde ',html.Em('otra mirada.')]),html.P('Descubrí películas y series a través de las opiniones reales del público. Preguntá, explorá y encontrá tu próxima historia favorita.'),html.Div([html.Button([html.Span(x),html.Span('↗')],id={'type':'suggestion','index':i},className='suggestion') for i,x in enumerate(SUGGESTIONS)],className='suggestions')],className='welcome')
def source_card(s):
    p=str(s.get('prediccion','')).lower()
    return html.Div([html.Div([html.Span(f"FUENTE {s['rank']:02d}" if isinstance(s['rank'],int) else f"FUENTE {s['rank']}",className='eyebrow'),html.Span(str(s.get('calificacion','—'))+' / 10',className='rating')],className='source-top'),html.H4(s.get('titulo_obra','')),html.Div([html.Span(str(s.get('genero_principal','')),className='tag'),html.Span(p,className='tag '+('positive' if p=='positiva' else 'negative' if p=='negativa' else '')),html.Span(str(s.get('origen_texto','')),className='tag')],className='tags'),html.P(str(s.get('texto',''))[:600])],className='source-card')
def conversation(h):
    if not h:return welcome()
    return [html.Div([html.Div([html.Small('VOS'),html.Div(t['question'])],className='user-bubble'),html.Div([html.Div('B',className='avatar'),html.Div([html.Small('BUTACA · CRÍTICO CINÉFILO'),dcc.Markdown(t['answer'],className='answer-text'),html.Small(f"{len(t.get('sources',[]))} fuentes recuperadas",className='muted')],className='answer-body')],className='assistant-bubble')],className='turn') for t in h]
def sources(h):
    if not h or not h[-1].get('sources'):return html.Div('Las reseñas utilizadas aparecerán aquí cuando haya evidencia recuperada.',className='empty-sources')
    return [source_card(s) for s in h[-1]['sources']]
app.layout=html.Div([dcc.Store(id='history',data=[]),html.Header([html.Div([html.Div('B',className='brand-icon'),html.Div([html.H1('BUTACA'),html.Small('EL CINE EN CONVERSACIÓN')])],className='brand'),html.Div([html.Span('●',className='dot'),' IA local · RAG'],className='status')],className='header'),html.Main([html.Aside([html.Div('ESTUDIO CINEMATOGRÁFICO',className='eyebrow'),html.H3('Explorá el cine'),html.P('Un asistente especializado en reseñas en español.'),html.Button('+  Nueva conversación',id='clear',className='new-chat'),html.Hr(),html.Div('TECNOLOGÍA',className='eyebrow'),*[html.Div([html.B(a),html.Small(b)],className='tech') for a,b in [('01 / RAG','Búsqueda semántica · FAISS'),('02 / DistilBETO','Clasificación de polaridad'),('03 / Qwen3','Generación local')]],html.Div('CUC · Minería de Textos\nProyecto 03',className='credits')],className='sidebar'),html.Section([html.Div([html.Span('Conversación'),html.Small('Sin spoilers · Basado en reseñas')],className='section-head'),dcc.Loading(html.Div(welcome(),id='chat',className='chat'),type='circle',color='#d9b77a'),html.Div(id='error',role='alert'),html.Div([dcc.Input(id='question',placeholder='Preguntá sobre una película, género o reseña…',debounce=False,autoComplete='off'),html.Button('Enviar  ↑',id='send',className='send')],className='composer'),html.Small('Las respuestas se generan con IA y pueden contener errores.',className='disclaimer')],className='center'),html.Aside([html.Div('EVIDENCIA DEL CORPUS',className='eyebrow'),html.H3('Detrás de la respuesta'),html.P('Fragmentos recuperados y polaridad estimada por el clasificador.'),html.Div(sources([]),id='sources')],className='evidence')],className='workspace')],className='shell')
@app.callback(Output('history','data'),Output('chat','children'),Output('question','value'),Output('sources','children'),Output('error','children'),Input('send','n_clicks'),Input('question','n_submit'),Input('clear','n_clicks'),Input({'type':'suggestion','index':ALL},'n_clicks'),State('question','value'),State('history','data'),prevent_initial_call=True)
def respond(a,b,c,clicks,q,h):
    trigger=ctx.triggered_id
    if trigger=='clear':return [],welcome(),'',sources([]),''
    if isinstance(trigger,dict):
        i=trigger['index']
        if not clicks or i>=len(clicks) or not clicks[i]:return (no_update,)*5
        q=SUGGESTIONS[i]
    if not q or not q.strip():return (no_update,)*5
    try: result=get_chatbot().answer(q.strip(),h)
    except Exception as e:return no_update,no_update,no_update,no_update,html.Div('No se pudo generar la respuesta: '+str(e),className='error-message')
    h=(h or [])+[result]
    return h,conversation(h),'',sources(h),''
if __name__=='__main__':app.run(debug=False)
