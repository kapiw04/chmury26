# Spark ML 101

[Prezentacja (PDF)](presentation/spark-ml-presentation.pdf)

## Uruchamianie dem

Uruchom Dockera. Polecenia wykonaj w katalogu projektu.

```bash
make build
make demo
```

`make demo` uruchamia wszystkie trzy dema. Przy pierwszym uruchomieniu skrypty generują dane syntetyczne.

| Polecenie | Demo |
|---|---|
| `make demo1` | [Przewidywanie rezygnacji klientów](demos/demo1_churn_pipeline.py), slajd 6 |
| `make demo2` | [Grupowanie klientów według zakupów](demos/demo2_customer_segmentation.py), slajd 11 |
| `make demo3` | [Przypisywanie zgłoszeń do kolejek](demos/demo3_nlp_ticket_triage.py), slajd 16 |
