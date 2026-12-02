"""Приветственный экран и переходы в существующий дашборд."""

from pathlib import Path

import streamlit as st

COURSEWORK_REPORT = Path(__file__).resolve().parents[1] / "coursework" / "Okno_zavoza_report.docx"
LOGO_PNG = Path(__file__).resolve().parent / "assets" / "logo.png"

_STYLES = """
<style>
.st-key-welcome {
    max-width: 1080px;
    margin: 0 auto;
}
.st-key-welcome_intro {
    padding: 3.2rem;
    border: 1px solid #ff4b4b;
    border-radius: 24px;
    background: #ff4b4b;
    color: #f4f9fc;
}
.st-key-welcome_intro h1 {
    color: #f4f9fc;
    font-size: clamp(2.6rem, 6vw, 4.4rem);
    font-weight: 700;
    letter-spacing: -0.045em;
    line-height: 1.1;
    padding: 0.3rem 0 1rem;
}
.st-key-welcome_intro .welcome-eyebrow {
    color: #a6dbe2;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    margin: 0;
}
.st-key-welcome_intro .welcome-lead {
    color: #e1edf3;
    font-size: clamp(1.1rem, 2.4vw, 1.35rem);
    line-height: 1.65;
    max-width: 760px;
    margin: 0 0 0.5rem;
}
.st-key-welcome_intro [data-testid="stCaptionContainer"] p {
    color: #b8cdd8;
    font-size: 0.9rem;
}
.st-key-welcome_actions button {
    min-height: 3.2rem;
    border-radius: 12px;
    font-weight: 600;
}
.st-key-welcome_actions [data-testid="stBaseButton-primary"] {
    background-color: #ff4b4b;
    border-color: #ff4b4b;
    color: white;
}
.st-key-welcome_actions [data-testid="stBaseButton-primary"]:hover {
    background-color: #e03e3e;
    border-color: #e03e3e;
}
.st-key-welcome_actions button:focus-visible {
    outline: 3px solid #ff4b4b;
    outline-offset: 3px;
}
@media (max-width: 640px) {
    .st-key-welcome_intro {
        padding: 1.6rem;
        border-radius: 18px;
    }
}
</style>
"""


def open_dashboard():
    st.session_state["dashboard_open"] = True


def show_welcome():
    st.session_state["dashboard_open"] = False
    st.query_params.pop("module", None)
    st.session_state.pop("flood_link_processed", None)
    st.session_state.pop("journey_link_processed", None)


def open_backhaul():
    """Совместимость старых переходов: общая рабочая вкладка."""
    st.query_params["module"] = "backhaul"


def open_routes():
    st.query_params["module"] = "routes"


def render_welcome():
    st.markdown(_STYLES, unsafe_allow_html=True)

    with st.container(key="welcome"):
        with st.container(key="welcome_intro"):
            if LOGO_PNG.exists():
                text_col, logo_col = st.columns([4, 1], vertical_alignment="center")
                with text_col:
                    st.markdown(
                        '<p class="welcome-eyebrow">Северный завоз · прогноз и планирование</p>',
                        unsafe_allow_html=True,
                    )
                    st.title("Окно завоза")
                    st.markdown(
                        '<p class="welcome-lead">Помогаем планировать поставки на Север, '
                        'пока сезонные пути открыты. Прогнозируем сроки открытия и закрытия '
                        'зимников и ледовых переправ и строим по ним график завоза.</p>',
                        unsafe_allow_html=True,
                    )
                    st.caption("Пилот в Якутии: зимник на Батагай и переправа Якутск — Нижний Бестях.")
                with logo_col:
                    st.image(str(LOGO_PNG), width=180)
            else:
                st.markdown(
                    '<p class="welcome-eyebrow">Северный завоз · прогноз и планирование</p>',
                    unsafe_allow_html=True,
                )
                st.title("Окно завоза")
                st.markdown(
                    '<p class="welcome-lead">Помогаем планировать поставки на Север, '
                    'пока сезонные пути открыты. Прогнозируем сроки открытия и закрытия '
                    'зимников и ледовых переправ и строим по ним график завоза.</p>',
                    unsafe_allow_html=True,
                )
                st.caption("Пилот в Якутии: зимник на Батагай и переправа Якутск — Нижний Бестях.")

        st.write("")
        with st.container(key="welcome_actions"):
            dashboard, document = st.columns(2, gap="medium")
            with dashboard:
                st.button(
                    "Открыть дашборд",
                    key="open_dashboard",
                    type="primary",
                    icon=":material/arrow_forward:",
                    on_click=open_dashboard,
                    width="stretch",
                )
            with document:
                try:
                    report = COURSEWORK_REPORT.read_bytes()
                except OSError:
                    st.warning("Отчёт по курсовой временно недоступен для скачивания.")
                else:
                    st.download_button(
                        "Скачать отчёт по курсовой (DOCX)",
                        data=report,
                        file_name=COURSEWORK_REPORT.name,
                        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                        key="download_project",
                        icon=":material/download:",
                        on_click="ignore",
                        width="stretch",
                    )

        st.caption("В дашборде — карта сезонных путей, прогнозы, риски проезда и экспериментальный прогноз паводков. "
                   "В отчёте — сценарий работы, методика и результаты проверки.")
        st.divider()

        data, forecast, plan = st.columns(3, gap="large")
        with data:
            st.markdown("**01 · Открытые данные**")
            st.write("Погода, замеры толщины льда и спутниковые наблюдения. Без установки датчиков.")
        with forecast:
            st.markdown("**02 · Прогноз окна**")
            st.write("Диапазон возможных дат открытия и закрытия пути с учётом неопределённости.")
        with plan:
            st.markdown("**03 · Решения о поездке**")
            st.write("Проверка даты проезда, полной массы машины и опубликованных ограничений дороги.")
