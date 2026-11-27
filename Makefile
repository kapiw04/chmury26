.PHONY: build demo demo1 demo2 demo3 clean

build:
	docker compose build spark-demo

demo:
	docker compose run --rm spark-demo

demo1:
	docker compose run --rm spark-demo python3 -m demos.demo1_churn_pipeline

demo2:
	docker compose run --rm spark-demo python3 -m demos.demo2_customer_segmentation

demo3:
	docker compose run --rm spark-demo python3 -m demos.demo3_nlp_ticket_triage

clean:
	rm -rf data/generated
