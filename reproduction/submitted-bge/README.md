# Снимок кода отправленного BGE

Эти четыре файла извлечены из проверенного Kaggle-прогона на L4. Используйте зависимости и закреплённые веса из [README проекта](../../README.md). Из корня репозитория выполните:

```bash
python -u reproduction/submitted-bge/bge_depth.py "$DATA" --weights weights-bge \
  --submission reproduced-bge.csv --report reproduced-bge.json
python scripts/check_submission.py "$DATA" reproduced-bge.csv
shasum -a 256 reproduced-bge.csv submissions/FINAL_BEST_SUBMISSION.csv
```

Ожидаемый SHA-256 CSV: `e131deac7e2c90d0fdcd835e3e3acd02141380d922a19676246a91db6b350d0d`.
