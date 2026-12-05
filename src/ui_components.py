"""Composants Streamlit légers, sans CSS dépendant du DOM interne."""
def render_metrics(items):
    import streamlit as st
    for col,(label,value) in zip(st.columns(len(items)),items):col.metric(label,value)

def plot_figure(fig,key):
    import streamlit as st
    st.plotly_chart(fig,use_container_width=True,key=key,config={'displaylogo':False,'scrollZoom':True})


def render_navigation(pages,state,nfmt):
    """Native Streamlit buttons: keyboard accessible, active page highlighted."""
    import streamlit as st
    if st.session_state.get('navigation_page') not in pages:
        st.session_state.navigation_page=pages[0]
    current=st.session_state.navigation_page
    # Cosmetic sidebar rules only; functionality does not depend on CSS.
    st.markdown('''<style>
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {gap:.45rem;}
    [data-testid="stSidebar"] button {border-radius:9px; min-height:2.6rem; justify-content:flex-start; padding-left:.85rem;}
    [data-testid="stSidebar"] button p {font-size:.94rem; text-align:left;}
    [data-testid="stSidebar"] button:hover {border-color:#22D3EE;}
    [data-testid="stSidebar"] button[kind="primary"] {background:#164456; color:#E3FBFF; border-color:#22D3EE;}
    </style>''',unsafe_allow_html=True)
    with st.sidebar:
        st.markdown('### ◈ RANSAC-LiDAR Studio')
        st.caption('LABORATOIRE 3D  /  V0.9.1')
        st.divider()
        st.caption('ESPACE DE TRAVAIL')
        def navigate(page):st.session_state.navigation_page=page
        for i,page in enumerate(pages):
            if i==4:st.caption('EXPLORATION ET LIVRAISON')
            st.button(f'{i:02d}   {page}',key=f'nav_btn_{i}',type='primary' if page==current else 'secondary',use_container_width=True,on_click=navigate,args=(page,))
    return current


def render_session_status(state,nfmt):
    import streamlit as st
    from src.session_manager import active_points
    with st.sidebar:
        st.divider();st.caption('SESSION EN COURS')
        if state['original'] is None:st.caption('Aucun nuage chargé')
        else:
            st.markdown('**'+state['name'].replace('*','\\*')+'**')
            st.caption(f"{nfmt(len(state['original']))} points importés · {nfmt(len(active_points(state)))} actifs")
            if state['result'] is not None:st.caption(f"{len(state['result']['planes'])} plans détectés")
            loader=state['loader']
            if loader.text_records is not None and loader.source_count<loader.text_records:
                st.caption(f'Échantillon PTS / {nfmt(loader.text_records)} points source')
