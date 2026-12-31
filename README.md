# Методы Оптимизации

Репозиторий студента по дисциплине «Методы оптимизации».

Грицкевич Константин Олегович (К3341, 465656, поток 1.2)  
ИТМО, 2026/27 учебный год, осенний семестр.

## Лабораторные работы

| № | Тема | Отчет                  | Материалы |
|---|---|------------------------|---|
| 1 | Линейное программирование, симплекс-метод | [PDF](lab1/report.pdf) | [Python](lab1/python_solution.py) · [Excel](lab1/excel_solution.xlsx) |
| 2 | Метод ломаных (Пиявского) | [PDF](lab2/report.pdf) | [Python](lab2/python_solution.py) · [график](lab2/visualization.png) · [график для бонуса](lab2/bonus_visualization.png) |
| 3 | Метод множителей Лагранжа | [PDF](lab3/report.pdf) | [Python](lab3/python_solution.py) · [график](lab3/visualization.png) |

## Запуск

Команды выполняются из папки с этим README, Python 3.11. Установка зависимостей:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Команды запуска лабораторных № 1–3:

```bash
python lab1/python_solution.py
python lab2/python_solution.py --plot lab2/visualization_run.png
python lab3/python_solution.py
```

Для бонуса ЛР №2: `python lab2/python_solution.py --second-derivative --plot lab2/bonus_visualization_run.png`.
