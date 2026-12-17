# 🐾 ГАВ! — Городской кусь

Браузерная 3D-игра на **Three.js + TypeScript + Vite**: волк бегает по просторному 3D-городу с двусторонним трафиком, собранному из отдельных элементов **POLYGON Mini - City Pack**, подкрадывается к горожанам и кусает их за попу.

## Играть / скачать

- **Онлайн (GitHub Pages):** https://damian5965.github.io/gaf/ *(собирается и публикуется workflow `.github/workflows/deploy.yml`)*
- **Готовый архив (без установки Node.js):** https://github.com/Damian5965/gaf/releases/latest
  1. Распакуйте `gaf-play.zip` в любую папку.
  2. Запустите `play-windows.bat` (Windows) или `play-mac-linux.command` (macOS / Linux).

## Локальный запуск из исходников

```bash
npm install
npm run dev
```

Сборка production-версии:

```bash
npm run build
npm run preview
```

## Управление

| Действие | Клавиши |
|---|---|
| Бег | `WASD` / Стрелки |
| Галоп | `Shift` |
| Красться (стелс-укус ×2) | `V` / `Alt` / `Left Ctrl` |
| Кусь! | `Пробел` / ЛКМ |
| Рык | `R` / ПКМ |
| Вой | `E` / `3` |
| Нюх (подсветка VIP) | `Q` / `F` |
| Сидеть (маскировка) | `C` / `1` |
| Лежать (маскировка + HP) | `X` / `2` |
| Камера | Мышь + колесо |
| Звук / Пауза | `M` / `P` / `Esc` |
