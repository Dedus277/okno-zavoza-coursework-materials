"""A3 presentation; factual dates are separate from operator assumptions."""
import json
from dataclasses import asdict
from math import isclose
from pathlib import Path
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from okno.corridor import CorridorConfig,POLICY_LABELS,compare_policies,run_sensitivity_check,weekly_dispatch_comparison,service_frontier,service_plan
from okno.corridor_data import case_inputs,verified_years

ROOT=Path(__file__).resolve().parents[1]


@st.cache_data(show_spinner=False)
def calculate(config,case,version,sensitivity=False):
    cfg=CorridorConfig(**config)
    c=case_inputs(case)
    results=compare_policies(cfg,c['ac'],c['ao'],c['cc'],c['co'],c['qc'],c['qo'],c['forecasts'])
    sens=run_sensitivity_check(cfg,c['ac'],c['ao'],c['cc'],c['co'],forecasts=c['forecasts'],
                               q20_close=c['qc'],q20_open=c['qo']) if sensitivity else None
    return c,results,sens


@st.cache_data(show_spinner=False)
def _service_frontier(config,case,version,rasputitsa):
    cfg=CorridorConfig(**config)
    c=case_inputs(case,rasputitsa) if case=='synthetic' else case_inputs(case)
    return service_frontier(cfg,c)


@st.cache_data(show_spinner='Оптимизатор ищет план под заданное ожидание…')
def _service(config,case,version,rasputitsa,wait_share):
    frontier,base=_service_frontier(config,case,version,rasputitsa)  # граница считается один раз на все доли
    cfg=CorridorConfig(**config)
    c=case_inputs(case,rasputitsa) if case=='synthetic' else case_inputs(case)
    plan,lever=service_plan(cfg,c,base['shortage_ton_days']*wait_share,frontier=frontier)
    return frontier,base,plan,lever


def render_service(cfg,case,version,rasputitsa):
    """Режим «сервис»: минимум расходов оператора при заданном ожидании получателя.

    Условная цена дня ожидания в расходы не входит — она только рычаг оптимизатора. Даты окна — календарные,
    прогноз не участвует: проверяется именно планирование."""
    st.subheader('Режим «сервис»: сколько стоит каждый день ожидания получателя')
    st.caption('Задайте, насколько ожидание получателя должно быть короче, чем при привычном предзавозе по календарю. '
               'Оптимизатор найдёт минимум расходов на перевозку и хранение при этом ограничении. Цена дня ожидания '
               'в расходы не входит — ничего не нужно предполагать. Даты окна у обоих способов одинаковые (календарь).')
    share=st.select_slider('Ожидание получателя относительно привычной схемы',
                           options=_SERVICE_SHARES,value=None if 'corr_service_share' in st.session_state else 1.0,key='corr_service_share',
                           format_func=lambda x:'как сейчас' if x==1.0 else f'{x:.0%} от текущего')
    frontier,base,plan,lever=_service(asdict(cfg),case,version,rasputitsa,share)
    if plan is None:
        st.warning('Такого короткого ожидания нельзя добиться при заданных мощностях — даже при любой цене ожидания.')
        return
    d=100*(plan['operating_cost_rub']/base['operating_cost_rub']-1)
    m1,m2,m3=st.columns(3)
    m1.metric('Расходы оператора',f"{plan['operating_cost_rub']/1e6:.2f} млн ₽",
              delta=f"{d:+.1f}% к привычной схеме",delta_color='inverse')
    m2.metric('Ожидание получателя',f"{plan['shortage_ton_days']:,.0f} т·сут".replace(',',' '),
              delta=f"{plan['shortage_ton_days']-base['shortage_ton_days']:+,.0f} т·сут".replace(',',' '),delta_color='inverse')
    m3.metric('Дни с невыполненными заказами',f"{plan['days_with_deficit']:.0f}",
              delta=f"{plan['days_with_deficit']-base['days_with_deficit']:+.0f}",delta_color='inverse')
    fig=go.Figure()
    # точки с ожиданием в разы длиннее привычного не показываем — они сжимают интересную часть графика
    fr=frontier[frontier.shortage_ton_days<=4*max(base['shortage_ton_days'],1)].sort_values('shortage_ton_days')
    fig.add_scatter(x=fr.shortage_ton_days,y=fr.operating_cost_rub/1e6,mode='lines+markers',name='Оптимизатор: что достижимо',
                    hovertemplate='ожидание %{x:,.0f} т·сут<br>расходы %{y:.2f} млн ₽<extra></extra>')
    fig.add_scatter(x=[base['shortage_ton_days']],y=[base['operating_cost_rub']/1e6],mode='markers',
                    marker=dict(size=14,symbol='diamond'),name='Привычный предзавоз по календарю')
    fig.add_scatter(x=[plan['shortage_ton_days']],y=[plan['operating_cost_rub']/1e6],mode='markers',
                    marker=dict(size=14,symbol='star'),name='Выбранный план')
    fig.update_layout(title='Расходы против ожидания получателя',xaxis_title='ожидание получателя, т·сут',
                      yaxis_title='расходы на перевозку и хранение, млн ₽',height=380)
    st.plotly_chart(fig,width='stretch',key='corr_service_chart')
    st.caption('Точка привычной схемы выше кривой — оптимизатор может то же дешевле; на кривой — схема уже близка '
               'к лучшему, и выбор только в том, что важнее: деньги или ожидание. Расходы включают одинаковую для всех '
               'оценку довоза остатка. Проверка на трёх подтверждённых сезонах: reports/real_prices_check.md.')


def render_weekly_dispatches(results,case,names):
    st.subheader('План отправок по неделям')
    st.caption(f"Существующий способ — {names['ml']}; экономический — {names['economic_ml']}. "
               'Оба используют одинаковые прогнозы. Неделя — 7 дней с начала расчёта; последняя может быть короче. '
               'Здесь собраны последовательные решения по мере обновления прогноза в течение сезона.')
    stages={'hub_dispatched_t':'Отправка из хаба',
            'rail_arrived_nb_t':'Прибытие в Нижний Бестях',
            'shipped_total_t':'Перевозка через Лену',
            'served_t':'Выдача потребителю'}
    stage=st.selectbox('Этап перевозки для недельного сравнения',list(stages),
                        format_func=stages.get,key='corr_weekly_stage')
    weekly=weekly_dispatch_comparison(results,case['start_date'])
    old=weekly[weekly.policy.eq('ml')].set_index('week')
    economic=weekly[weekly.policy.eq('economic_ml')].set_index('week')
    if case['start_date'] is None:
        periods='Дни '+(old.day_start+1).astype(str)+' — '+(old.day_end+1).astype(str)
    else:
        periods=(pd.to_datetime(old.week_start_date).dt.strftime('%d.%m.%Y')+' — '+
                 pd.to_datetime(old.week_end_date).dt.strftime('%d.%m.%Y'))
    view=pd.DataFrame({'Неделя':old.index,'Период':periods,
        'Существующий способ, т':old[stage],'Экономический способ, т':economic[stage],
        'Разница, т':economic[stage]-old[stage]}).reset_index(drop=True)
    st.dataframe(view.round(2),hide_index=True,width='stretch',key='corr_weekly',column_config={
        col:st.column_config.NumberColumn(format='localized') for col in view if col!='Период'})
    chart=go.Figure()
    for col in ('Существующий способ, т','Экономический способ, т'):
        chart.add_bar(x=view.Неделя,y=view[col],name=col,customdata=view.Период,
                      hovertemplate='Неделя %{x}<br>%{customdata}<br>%{y:,.2f} т<extra>%{fullData.name}</extra>')
    chart.update_layout(barmode='group',title=f'{stages[stage]} по неделям',
                        xaxis_title='Неделя с начала расчёта',yaxis_title='т',height=360)
    st.plotly_chart(chart,width='stretch',key='corr_weekly_chart')
    st.caption('Разница = экономический − существующий. Меньшая отправка за одну неделю может означать перенос '
               'на другую; выполнение спроса и общие расходы показаны в итоговом сравнении. '
               'Прибытие по ж/д учитывает время в пути. Перевозка через Лену включает штатный и резервный каналы.')
    st.download_button('Скачать недельные отправки',weekly.to_csv(index=False).encode('utf-8-sig'),
                        'corridor-weekly.csv','text/csv',key='corr_weekly_download')



_SERVICE_SHARES = (1.5, 1.25, 1.0, 0.75, 0.5, 0.25, 0.1)
_SETTINGS_FORMAT = "okno-zavoza-corridor-v1"
_SETTINGS_MAX_BYTES = 16_384
_PARAMETER_LIMITS = {
    'corr_d': (10., 50., 1.),
    'corr_qmax': (35., 120., 5.),
    'corr_qalt': (0., 20., 1.),
    'corr_vmax': (300., 1200., 50.),
    'corr_crail': (4000., 15000., 500.),
    'corr_hnb': (5., 1000., 2.5),
    'corr_cnorm': (100., 4000., 25.),
    'corr_calt': (15000., 60000., 1000.),
    'corr_hyak': (5., 500., 2.5),
    'corr_hover': (300., 1200., 25.),
    'corr_pdef': (0., 25000., 500.),
    'corr_rasp_len': (15, 60, 1),
    'corr_rail_days': (0, 20, None),
    'corr_rail_cap': (1., 1000., None),
    'corr_overflow_cap': (0., 5000., None),
}


def _parameter(container, label, key, default, **kwargs):
    lower, upper, step = _PARAMETER_LIMITS[key]
    value = None if key in st.session_state else default
    if step is None:
        return container.number_input(label, lower, upper, value, key=key, **kwargs)
    return container.slider(label, lower, upper, value, step, key=key, **kwargs)


def _export_settings(state):
    keys = (*_PARAMETER_LIMITS, "corr_scenario", "corr_service_share")
    return json.dumps(
        {"format": _SETTINGS_FORMAT, "settings": {key: state[key] for key in keys}},
        ensure_ascii=False, allow_nan=False, indent=2,
    ).encode("utf-8")


def _load_settings(raw, scenarios):
    if len(raw) > _SETTINGS_MAX_BYTES:
        raise ValueError("Файл настроек слишком большой.")
    try:
        payload = json.loads(raw)
    except (ValueError, RecursionError):
        raise ValueError("Файл не содержит корректный JSON.") from None
    if not isinstance(payload, dict) or payload.get("format") != _SETTINGS_FORMAT:
        raise ValueError("Выберите JSON, сохранённый из сквозного коридора А3.")
    settings = payload.get("settings")
    if not isinstance(settings, dict) or set(settings) != {
        *_PARAMETER_LIMITS, "corr_scenario", "corr_service_share",
    }:
        raise ValueError("В файле отсутствуют настройки или есть неизвестные поля.")
    if type(settings["corr_scenario"]) not in (int, str) or settings["corr_scenario"] not in scenarios:
        raise ValueError("В файле указан недоступный сезон.")
    share = settings["corr_service_share"]
    if type(share) not in (int, float) or share not in _SERVICE_SHARES:
        raise ValueError("В файле указан недоступный лимит ожидания.")
    for key, (lower, upper, step) in _PARAMETER_LIMITS.items():
        value = settings[key]
        kinds = (int,) if type(lower) is int else (int, float)
        if type(value) not in kinds or not lower <= value <= upper:
            raise ValueError("Одно из значений выходит за допустимые пределы.")
        if step is not None:
            scaled = (value - lower) / step
            if not isclose(scaled, round(scaled), rel_tol=0, abs_tol=1e-8):
                raise ValueError("Одно из значений не соответствует шагу настройки.")
        settings[key] = type(lower)(value)
    settings["corr_service_share"] = float(share)
    return settings


def render_corridor():
    st.subheader("Сквозной логистический коридор из 4 звеньев (Кейс А3)")
    st.caption("Хаб → железная дорога → Нижний Бестях → переправа → склад Якутска. "
               "Сезон коридора выбирается ниже. "
               "Старые правила предзавоза сохранены. Экономический план выбирает суточную загрузку "
               "ж/д и переправы по минимуму затрат при известных на день решения данных.")
    decision_panel = st.container()
    options=sorted(verified_years(),reverse=True)+['synthetic']
    with st.expander("Сохранить или восстановить настройки расчёта"):
        st.caption("Файл хранится у вас. В новом сеансе загрузите его, чтобы вернуть сезон, тарифы, мощности и лимит ожидания.")
        upload = st.file_uploader("Файл настроек", type=["json"], key="corr_settings_upload")
        if st.button("Восстановить настройки", disabled=upload is None, key="corr_settings_restore"):
            try:
                restored = _load_settings(upload.getvalue(), options)
            except ValueError as error:
                st.error(str(error))
            else:
                st.session_state.update(restored)
                st.success("Настройки восстановлены. Ниже показан пересчитанный план.")
        settings_download = st.empty()
    case=st.selectbox("Сценарий / подтверждённый сезон",options,key='corr_scenario',
                      format_func=lambda y:'Искусственный сценарий (не CatBoost)' if y=='synthetic' else f'{y}: реальные даты переправы')
    with st.expander("Параметры и тарифы 4 звеньев маршрута",expanded=False):
        st.caption("По умолчанию — реальные цены: ж/д ≈ 11 000 ₽/т (до Беркакита), паром ≈ 375 ₽/т (тариф 2025), судно на "
                   "воздушной подушке 25 000 ₽/т (2026), хранение на нефтебазах Якутии ≈ 22 ₽/т·сут (2024); источники — "
                   "data/external/tariffs.csv и prices.csv. Спрос, мощности, склады и цена дня ожидания — допущения.")
        k1,k2,k3=st.columns(3)
        vals=dict(daily_demand_tons=_parameter(k1, 'Суточная потребность d, т/сут', 'corr_d', 25.),
            crossing_cap_normal_tons=_parameter(k1, 'Штатная пропускная способность, т/сут', 'corr_qmax', 60.),
            crossing_cap_alt_tons=_parameter(k1, 'Лимит резерва в распутицу, т/сут', 'corr_qalt', 8.),
            yak_warehouse_cap_tons=_parameter(k1, 'Ёмкость основного склада, т', 'corr_vmax', 650.),
            rail_cost_per_ton=_parameter(k2, '1. Тариф ж/д, ₽/т', 'corr_crail', 11000.),
            nb_holding_cost_per_ton_day=_parameter(k2, '2. Хранение в Н. Бестяхе, ₽/т·сут', 'corr_hnb', 22.5),
            crossing_cost_normal=_parameter(k2, '3а. Штатная переправа, ₽/т', 'corr_cnorm', 375.),
            crossing_cost_alt=_parameter(k2, '3б. Резервная переправа, ₽/т', 'corr_calt', 25000.),
            yak_holding_cost_per_ton_day=_parameter(k3, '4а. Хранение в Якутске, ₽/т·сут', 'corr_hyak', 22.5),
            yak_overflow_cost_per_ton_day=_parameter(k3, '4б. Хранение на доп. складе, ₽/т·сут', 'corr_hover', 600.),
            shortage_penalty_per_ton_day=_parameter(k3, 'Штраф ожидания, ₽/т·сут', 'corr_pdef', 12000.))
        ras=_parameter(k3, 'Распутица только для искусственного сценария, сут', 'corr_rasp_len', 38,disabled=case!='synthetic')
        vals['rail_lead_time_days']=_parameter(k1, 'Ход по железной дороге, сут', 'corr_rail_days', 6)
        vals['rail_cap_tons']=_parameter(k2, 'Лимит отправки по ж/д, т/сут', 'corr_rail_cap', 120.)
        vals['yak_overflow_capacity_tons']=_parameter(k3, 'Доступный дополнительный склад, т', 'corr_overflow_cap', 0.)
    cfg=CorridorConfig(**vals)
    if min(cfg.crossing_cap_normal_tons,cfg.rail_cap_tons)<=cfg.daily_demand_tons:
        st.warning('Пропускная способность ж/д или переправы не превышает суточное потребление: резерва под предзавоз нет.')
    version=tuple(p.stat().st_mtime_ns if p.exists() else 0 for p in [ROOT/'okno/corridor.py',ROOT/'okno/economic_planner.py',ROOT/'okno/corridor_data.py',
        ROOT/'data/rosstat_prices/yakutsk_mchs_crossing_dates.csv',ROOT/'reports/window_forecasts_a3.csv'])
    want_sens=st.checkbox('Рассчитать чувствительность ±30%',key='corr_sensitivity')
    if case=='synthetic':
        c=case_inputs(case,ras)
        results=compare_policies(cfg,c['ac'],c['ao'],c['cc'],c['co'],c['qc'],c['qo'],c['forecasts'])
        sens=run_sensitivity_check(cfg,c['ac'],c['ao'],c['cc'],c['co'],forecasts=c['forecasts'],q20_close=c['qc'],q20_open=c['qo']) if want_sens else None
    else:
        c,results,sens=calculate(asdict(cfg),case,version,want_sens)
    with decision_panel:
        st.markdown('### Где ограничение всей доставки?')
        st.caption('Диагностика выбранного ниже сезона: одна мощность увеличивается на 10%, остальные условия и календарное правило отправок сохраняются. Это исторический модельный эксперимент, а не обещание доступности дополнительной техники.')
        from okno.bottlenecks import diagnose_corridor
        diagnostic = diagnose_corridor(cfg, c)
        st.dataframe(diagnostic.rename(columns={'Мощность':'Исходная мощность, т/сут', 'Проверяемая_мощность':'Проверяемая мощность, т/сут', 'Сокращение_ожидания_т_сут':'Сокращение ожидания, т·сут', 'Сокращение_остатка_т':'Сокращение остатка, т'}), hide_index=True, width='stretch')
        best = diagnostic.loc[diagnostic['Сокращение_ожидания_т_сут'].idxmax()]
        if best['Сокращение_ожидания_т_сут'] > 1e-7:
            st.write(f"Наибольшее сокращение ожидания в этом эксперименте: **{best['Участок']}**.")
        else:
            st.info('Ни одно из проверенных увеличений мощности не сокращает ожидание. Причина может быть в сроках, запасах или сочетании ограничений.')
        st.caption('Нулевая мощность остаётся нулевой: новый канал не придумывается. Ёмкость склада не увеличивается. Показатель не доказывает единственную причину задержки; стоимость приобретения мощности не задана.')
    names=dict(POLICY_LABELS)
    if case=='synthetic':
        names['ml']='Предзавоз: ручное предупреждение'
        names['economic_ml']='Экономический: ручное предупреждение'
    st.info(c['note'])
    if not c['model_available']:
        st.warning('ML для этого сезона заменён календарным q20. Его результат нельзя считать выигрышем модели.')
    if case!='synthetic':
        start=pd.Timestamp(c['start_date'])
        close=start+pd.Timedelta(days=c['ac']);op=start+pd.Timedelta(days=c['ao'])
        st.write(f"Подтверждённый разрыв: **{close:%d.%m.%Y} — {op:%d.%m.%Y}**, {c['ao']-c['ac']} суток. "
                 "Это факты для оценки: до наступления события план их не получает.")
        for i,url in enumerate(c['sources']):
            st.markdown(f"[Источник {'закрытия' if i==0 else 'открытия'}]({url})")
    # Сначала — проверенный результат без допущения о цене ожидания; сравнение шести способов ниже зависит от «штрафа ожидания».
    render_service(cfg,case,version,ras)
    settings_download.download_button(
        "Скачать настройки", _export_settings(st.session_state),
        "okno-corridor-settings.json", "application/json", key="corr_settings_download", on_click="ignore",
    )
    st.subheader('Сравнение шести способов планирования')
    st.caption('Это сравнение включает условный «штраф ожидания» из параметров выше (по умолчанию 12 000 ₽ за тонну в сутки — '
               'допущение, реальную цену знает только получатель). При высоком штрафе экономический план выглядит намного выгоднее, '
               'при низком — почти нет. Вывод без этого допущения — в режиме «сервис» выше.')
    summary=pd.DataFrame([dict(policy=p,**r[0]) for p,r in results.items()]).set_index('policy')
    if st.session_state.get('corr_focus') not in results:
        st.session_state['corr_focus']='economic_ml'
    focus=st.selectbox('Подход для подробного сравнения',list(results),index=None,
                       format_func=names.get,key='corr_focus')
    before,after=summary.loc['calendar'],summary.loc[focus]
    st.write(f'**Выбран: {names[focus]}**')
    if focus.startswith('economic_'):
        st.caption('Экономический план минимизирует перевозку, хранение и стоимость ожидания до конца общего горизонта. '
                   'Он обязан выполнить спрос к сроку, если это физически возможно; иначе сначала минимизирует недовоз. '
                   'Исполняется только решение на сегодня. Ошибка прогноза может ухудшить фактический результат; '
                   'это не гарантия минимальных расходов в реальности. Страховой запас старых правил в эту цель не входит.')
    if not after.terminal_service_complete:
        st.warning(f'К концу расчёта не выполнено {after.terminal_backlog_tons:,.1f} т заказов. Сравнивайте расходы вместе с объёмом и ожиданием.')
    m1,m2,m3,m4=st.columns(4)
    m1.metric('Расходы с оценкой довоза остатка',f'{after.total_cost_rub/1e6:.2f} млн ₽',
        delta=f'{(after.total_cost_rub-before.total_cost_rub)/1e6:+.2f} млн ₽ ({100*(after.total_cost_rub/before.total_cost_rub-1):+.2f}%) к медиане',delta_color='inverse')
    m2.metric('Разница со старым предзавозом ML',f"{(after.total_cost_rub-summary.loc['ml','total_cost_rub'])/1e6:+.2f} млн ₽")
    m3.metric('Дни с невыполненными заказами',f'{after.days_with_deficit:.0f}',delta=f'{after.days_with_deficit-before.days_with_deficit:+.0f}',delta_color='inverse')
    m4.metric('Хранение в Якутске',f'{after.cost_holding_yak_rub/1e6:.2f} млн ₽',delta=f'{(after.cost_holding_yak_rub-before.cost_holding_yak_rub)/1e6:+.2f} млн ₽',delta_color='off')
    view=summary[['total_cost_rub','cash_cost_rub','terminal_commitment_rub','served_tons','terminal_backlog_tons','shortage_ton_days','tons_stuck_nb_ton_days']].copy()
    view.index=view.index.map(names)
    view.index.name='Способ'
    view.columns=['Расходы с довозом, ₽','Расходы за период, ₽','Оценка довоза остатка, ₽','Получено потребителем, т','Не выполнено к концу, т','Ожидание, т·сут','Хранение Н.Бестях, т·сут']
    st.dataframe(view.round(2),width='stretch',key='corr_summary',column_config={
        col:st.column_config.NumberColumn(format='localized') for col in view.columns})
    st.caption(f'Потребность за {cfg.horizon_days} суток: {cfg.daily_demand_tons*cfg.horizon_days:,.0f} т. '
               f'Начальный запас у всех: {after.initial_yak_tons:,.0f} т; отправки прибывают через {cfg.rail_lead_time_days} сут. '
               f'Дополнительное место на складе: {cfg.yak_overflow_capacity_tons:g} т. '
               'Неисполненные заказы сохраняются; штраф считается за каждый день их ожидания.')
    st.caption('Чтобы уменьшение запаса к концу периода не выдавало себя за экономию, у всех способов одинаково '
               'оценён будущий довоз оставшегося заказанного груза: ж/д для остатка в хабе и штатная переправа '
               'для груза в хабе, в пути и в Нижнем Бестяхе. Это расчётная оценка без будущего хранения, '
               'а не выполненные рейсы. Расходы за период показаны отдельно.')
    render_weekly_dispatches(results,c,names)
    chart=go.Figure()
    for col,title in [('cost_rail_rub','Ж/д'),('cost_holding_nb_rub','Хранение Н.Бестях'),
        ('cost_crossing_normal_rub','Штатная переправа'),('cost_crossing_alt_rub','Резерв'),
        ('cost_holding_yak_rub','Склад Якутска'),('cost_shortage_rub','Ожидание'),
        ('terminal_commitment_rub','Оценка довоза остатка')]:
        chart.add_bar(x=[names[p] for p in summary.index],y=summary[col]/1e6,name=title)
    chart.update_layout(barmode='stack',title='Все звенья и издержки ожидания',yaxis_title='млн ₽',height=430)
    st.plotly_chart(chart,width='stretch')
    chart=go.Figure()
    for p in ('calendar','ml','economic_ml'):
        daily=results[p][1]
        chart.add_scatter(x=daily.day,y=daily.inv_yak_t,name=names[p])
    chart.add_scatter(x=results[focus][1].day,y=results[focus][1].inv_nb_t,name='Правый берег: выбранный подход',line=dict(dash='dot'))
    chart.add_vrect(x0=c['ac'],x1=c['ao'],fillcolor='red',opacity=.08,line_width=0)
    chart.add_hline(y=cfg.yak_warehouse_cap_tons+cfg.yak_overflow_capacity_tons,line_dash='dash',annotation_text='всё доступное место')
    chart.update_layout(title='Запасы и фактическая распутица',height=400,xaxis_title='день от начала расчёта',yaxis_title='т')
    st.plotly_chart(chart,width='stretch')
    with st.expander('Проверить даты решений, отправки и грузы в пути'):
        st.caption('Журнал выбранного подхода. optimal означает минимум по известному тогда прогнозу; '
                   'optimal_with_unavoidable_shortfall — выполнить весь спрос при таком прогнозе невозможно.')
        st.dataframe(results[focus][1],hide_index=True,width='stretch')
        st.dataframe(summary[['terminal_hub_tons','terminal_in_transit_tons','terminal_nb_tons','terminal_yak_tons','terminal_backlog_tons','mass_balance_error_tons']],width='stretch')
    if sens is not None:
        st.caption(f'Проверено {len(sens)} различных конфигураций; знак эффекта не задан заранее. Это не вероятность успеха.')
        st.dataframe(sens,width='stretch',hide_index=True)
    fcpath=ROOT/'reports/window_forecasts_a3.csv'
    if fcpath.exists() and case!='synthetic':
        f=pd.read_csv(fcpath);f=f[f.hydro_year==case]
        chart=go.Figure()
        chart.add_scatter(x=list(f.issue_date)+list(f.issue_date[::-1]),y=list(f.q90)+list(f.q10[::-1]),fill='toself',line=dict(width=0),name='Физическое вскрытие q10–q90')
        chart.add_scatter(x=f.issue_date,y=f.q20,name='q20 физического события')
        chart.add_scatter(x=f.issue_date,y=f.q50,name='q50 физического события')
        chart.update_layout(title='Прогнозы выпускаются последовательно; это не разрешение проезда',yaxis_title='день от 1 сентября',height=350)
        st.plotly_chart(chart,width='stretch')
    out=pd.concat([daily.assign(policy=name) for name,(_,daily) in results.items()],ignore_index=True)
    st.download_button('Скачать дневной журнал коридора',out.to_csv(index=False).encode('utf-8-sig'),'corridor-daily.csv','text/csv',key='corr_download')
