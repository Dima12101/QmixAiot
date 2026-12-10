"""Generate a reproducibility report strictly from the stored CSVs."""
from pathlib import Path
import pandas as pd

def main(output='results_review_v2'):
    out=Path(output)
    s=pd.read_csv(out/'summary.csv');p=pd.read_csv(out/'paired_statistics.csv');b=pd.read_csv(out/'benchmark_comparisons.csv')
    c=pd.read_csv(out/'conflict_diagnostics.csv')
    raw=pd.read_csv(out/'raw_evaluation.csv')
    def f(x):return f'{x:.2f}'.replace('.',',')
    def val(m,r):return float(s[(s.method==m)&(s.stress==r)].iloc[0].dcr_mean)
    lines=['# Повторное исследование QMIX — результаты второго рецензирования','',
        'Все значения ниже рассчитаны из `raw_evaluation.csv`, `paired_statistics.csv`, `benchmark_comparisons.csv` и `conflict_diagnostics.csv`.',
        f'Всего записей оценки: **{len(raw)}**. Контрольные потоки: 6000–6007. Каждая оценка длится 120 модельных секунд.',
        'Независимые обучения: 10 для структурированного QMIX и его варианта с разрешённым отказом; 5 для трёх остальных абляций.','',
        '## DCR по шести заранее определённым режимам','',
        '| Режим | QMIX-узлы, % | Round Robin, % | Greedy, % |','|---|---:|---:|---:|']
    order=['baseline_024','baseline_036','hetero_strong_024','deadlines_tight_024','contention_024','combined_024']
    for r in order:
        lines.append(f'| `{r}` | {f(val("structured_qmix",r))} | {f(val("round_robin",r))} | {f(val("greedy",r))} |')
    lines+=['','## Парные разности DCR при λ = 0,24','',
        '| Сравнение (полная модель минус вариант) | Число пар | Средняя разность, п. п. | 95%-й интервал | p после Холма |',
        '|---|---:|---:|---:|---:|']
    for _,r in p[p.stress=='baseline_024'].iterrows():
        lines.append(f'| `{r.contrast}` | {int(r.n_pairs)} | {f(r.mean_difference_pp)} | [{f(r.ci95_lower)}; {f(r.ci95_upper)}] | {r.holm_p:.4f} |')
    lines+=['','## Конкуренция за ресурсы','']
    for m in ['structured_qmix','round_robin']:
        v=c[(c.method==m)&(c.stress=='contention_024')].assignment_conflict_rejections.mean()
        lines.append(f'- `{m}`: {f(v)} отказов из-за недопустимого назначения на контрольный поток в среднем.')
    lines+=['','## Ограничения интерпретации','',
        '- Имитационная модель синтетическая, не откалибрована по промышленным данным.',
        '- Условия проверялись без повторного обучения модели для каждого режима.',
        '- Для трёх абляций выполнено только по пять независимых обучений; интервалы остаются широкими.',
        '- Проверочные потоки фиксированы; интервалы отражают изменчивость обучения при этих потоках, а не все возможные режимы нагрузки.',
        '- `energy_proxy` — условный показатель вычислительных затрат, не измерение потребления электроэнергии.',
        '- Все алгоритмы используют общую маску допустимости, содержащую предметные оценки сроков; влияние этой маски на относительные результаты отдельно не изолировалось.',
        '', '## Воспроизведение','',
        'См. `REVIEW_V2_PROTOCOL_RU.md` и `qmix_aiot/review_v2.py`. Команды обучения, оценки и статистического анализа указаны в протоколе.',
        '']
    (out/'RESULTS_V2_RU.md').write_text('\n'.join(lines),encoding='utf-8')
    print(out/'RESULTS_V2_RU.md')

if __name__=='__main__':main()
