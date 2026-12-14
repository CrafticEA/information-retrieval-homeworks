#let blue = rgb("#102D69")
#let light = rgb("#EEF3FA")
#let teal = rgb("#276A78")
#let border = rgb("#C9D4E4")
#set page(width: 960pt, height: 540pt, margin: 0pt, fill: white)
#set text(font: "HSE Sans", size: 19pt, fill: blue, lang: "ru")
#set par(leading: 0.55em, spacing: 0.8em)
#set document(title: "VK MARCO — ранжирование документов", author: "Тимур Шакиров")
#set table(inset: (x: 13pt, y: 10pt),
  fill: (x, y) => if y == 0 { blue } else if calc.even(y) { light } else { white },
  stroke: (top: none, left: none, right: none, bottom: 0.5pt + border))
#show table.cell.where(y: 0): set text(fill: white, weight: "bold")

#let at(x, y, w, body) = place(top + left, dx: x, dy: y, block(width: w, body))
#let slide(title, body) = {
  pagebreak()
  at(40.7pt, 36.6pt, 35.3pt, image("assets/hse_logo.png", width: 35.3pt))
  at(90pt, 39pt, 700pt, text(size: 13pt)[Финальный проект по информационному поиску])
  at(46.1pt, 99pt, 867pt, text(size: 27pt, weight: "semibold", title))
  at(46.1pt, 157pt, 867pt, body)
  at(890pt, 508pt, 30pt, align(right, context text(size: 12pt, counter(page).display())))
}
#let panel(title, body) = block(width: 100%, fill: light, inset: 18pt, radius: 3pt)[
  #text(size: 23pt, weight: "semibold", title)
  #v(9pt)
  #body
]
#let node(title, subtitle) = block(width: 100%, height: 82pt,
  fill: light, stroke: 0.8pt + border, inset: 10pt)[
  #align(center + horizon)[#text(size: 18pt, weight: "semibold", title)
    #v(5pt)
    #text(size: 14pt, subtitle)]
]
#let arrow = align(center, text(size: 23pt)[→])
#let source(body) = text(size: 12pt, fill: teal, body)

#place(top + left, image("assets/hse_cover_background.jpg", width: 960pt, height: 540pt))
#at(79.8pt, 75.8pt, 69.8pt, image("assets/hse_cover_logo.png", width: 69.8pt))
#at(163.4pt, 93.5pt, 300pt, text(size: 16pt)[Информационный поиск])
#at(80.9pt, 185pt, 750pt, text(size: 39pt, weight: "semibold")[
  VK MARCO\ Ранжирование документов
])
#at(80.9pt, 325pt, 700pt, text(size: 21pt)[RuModernBertBase и LightGBM])
#at(80.9pt, 378pt, 650pt, text(size: 16pt)[Финальный проект])
#at(80.9pt, 420pt, 650pt, text(size: 16pt)[Тимур Шакиров])
#at(80.9pt, 487pt, 350pt, text(size: 12pt, style: "italic")[Санкт-Петербург, 2026])

#slide([Задача переранжирования])[
  Для каждого поискового запроса VK MARCO уже задан список документов.
  Нужно поднять документы, которые лучше отвечают на запрос.
  #v(26pt)
  #grid(columns: (1fr, 34pt, 1fr, 34pt, 1fr), align: horizon,
    node([Вход], [Запрос и документы-кандидаты]), arrow,
    node([Переранжирование], [Оценка каждой пары]), arrow,
    node([Выход], [Кандидаты в порядке релевантности]),
  )
  #v(27pt)
  #panel([Как оценивается выдача])[
    nDCG\@10 сравнивает первые десять позиций с идеальным порядком.
    Оценки релевантности идут от 0 до 3. Ошибки в начале списка влияют на метрику сильнее.
  ]
]

#slide([Данные и разбиение по запросам])[
  #table(columns: (1.4fr, .8fr, 2fr), align: (left, right, left),
    [Выборка], [Запросы], [Назначение],
    [Обучение], [10 181], [Обучение моделей для локальной оценки],
    [Валидация], [2 181], [Подбор чекпойнта и доли LightGBM],
    [Контроль], [2 181], [Локальная оценка nDCG\@10],
    [Тест Kaggle], [2 000], [Скоры для 63 546 кандидатов],
  )
  #v(16pt)
  #grid(columns: (1fr, 1fr), gutter: 30pt,
    [*460 030 оценок* релевантности\ из официальных файлов конкурса.],
    [*16,8 ГБ текста.* Читаем корпус потоково и сохраняем нужные фрагменты.],
  )
  #v(13pt)
  Все кандидаты одного запроса попадают в одну выборку.
  #v(8pt)
  #source[Официальные файлы VK MARCO. Seed разбиения 20261205]
]

#slide([Кросс-энкодер и текстовые признаки])[
  #grid(columns: (1fr, 1fr), gutter: 28pt,
    panel([RuModernBertBase])[
      Оценивает пару «запрос — документ». На входе заголовок, начало страницы и фрагмент с лучшим совпадением по словам запроса.
    ],
    panel([LightGBM LambdaRank])[
      Ранжирует кандидатов по BM25F, совпадениям слов и фраз, символьным признакам и согласованности с другими документами.
    ],
  )
  #v(23pt)
  #text(weight: "semibold")[Как считается согласованность]
  #v(6pt)
  Согласованность показывает, повторяются ли термины документа у других кандидатов того же запроса. Вклад этих кандидатов взвешивается по BM25F.
]

#slide([Обучение и усреднение весов])[
  #grid(columns: (1fr, 28pt, 1fr, 28pt, 1fr, 28pt, 1fr), align: horizon,
    node([Открытая база], [149 млн параметров]), arrow,
    node([Две эпохи], [AdamW, LR 3 × 10⁻⁵]), arrow,
    node([Ещё одна эпоха], [Новый AdamW, LR 10⁻⁵]), arrow,
    node([Итоговый чекпойнт], [Среднее весов 50/50]),
  )
  #v(21pt)
  #grid(columns: (1fr, 1fr), gutter: 30pt,
    [*Обучение* #v(6pt)
      Шесть кандидатов на обучающий запрос. Функция потерь учитывает оценки 0–3 и порядок документов. Лимит входа 160 токенов.],
    [*Весовое усреднение* #v(6pt)
      Сохраняется лучший чекпойнт первых двух эпох. Его веса усредняются с весами после ещё одной эпохи. Для инференса достаточно одного чекпойнта.],
  )
  #v(14pt)
  #source[RTX 5060 Ti. Около 27 минут обучения RuModernBertBase с валидацией, до 8 ГиБ VRAM по PyTorch]
]

#slide([Инференс и сборка сабмита])[
  #grid(columns: (1fr, 28pt, 1fr, 28pt, 1fr, 28pt, 1fr), align: horizon,
    node([Пара запроса и документа], [Кандидат из objects.csv]), arrow,
    node([Два скора], [RuModernBertBase и LightGBM]), arrow,
    node([Смешивание], [70% энкодер / 30% LightGBM]), arrow,
    node([Сабмит], [ObjectId,Score]),
  )
  #v(25pt)
  #panel([Нормировка внутри запроса])[
    Перед смешиванием вычитаем среднее скора среди кандидатов запроса
    и делим на стандартное отклонение. Так обе ветки получают сопоставимый масштаб.
  ]
  #v(18pt)
  RuModernBertBase читает до 224 токенов. LightGBM для сабмита обучен на всех 14 543 размеченных запросах.
]

#slide([Что добавляет LightGBM])[
  #table(columns: (2.1fr, 1fr), align: (left, right),
    [Вариант], [Локальный nDCG\@10],
    [BM25F], [0,59808],
    [RuModernBertBase без усреднения весов], [0,67860],
    [RuModernBertBase с усреднёнными весами], [0,67935],
    [*RuModernBertBase с усреднёнными весами + LightGBM*], [*0,68608*],
  )
  #v(16pt)
  #text(fill: teal, size: 24pt, weight: "semibold")[+0,00673]
  #h(10pt)
  от LightGBM поверх усреднённого RuModernBertBase.
  #v(10pt)
  95%-й парный bootstrap-интервал от 0,00392 до 0,00964 на всех 2 181 контрольных запросах.
  #v(8pt)
  #source[Для локального сравнения LightGBM обучен на 10 181 запросе]
]

#slide([Итоговый результат на Kaggle])[
  #grid(columns: (1.2fr, 1fr), gutter: 28pt,
    panel([0,68347])[
      Private nDCG\@10\
      *1-е место в итоговом рейтинге*
    ],
    panel([0,68315])[
      Лучший public nDCG\@10\
      Около 51% теста
    ],
  )
  #v(24pt)
  #text(weight: "semibold")[Выбранный пайплайн]
  #v(6pt)
  RuModernBertBase с усреднёнными весами и один LightGBM. Кросс-энкодер делает один проход на пару «запрос — документ».
]

#slide([Приложение. Воспроизведение сабмита])[
  #panel([Обучение, инференс и сверка])[
    ```bash
    python solution.py /path/to/data --train
    python solution.py /path/to/data --submission_file submission.csv
    python verify_submission.py /path/to/data submission.csv
    ```
  ]
  #v(24pt)
  Скрипт проверки сверяет порядок ObjectId, проверяет скоры и сравнивает файл с эталонным CSV.
  #v(15pt)
  Для расчёта локального nDCG\@10 к запуску инференса можно добавить флаг `--evaluate`.
]
