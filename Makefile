.PHONY: doctor build pull config up wait smoke status logs stop eval acceptance export-offline

doctor:
	./scripts/doctor.sh

build:
	./scripts/build.sh

pull:
	./scripts/pull.sh

config:
	./scripts/compose.sh config

up:
	./scripts/compose.sh up --detach --pull never

wait:
	./scripts/wait-ready.sh

smoke:
	./scripts/smoke-test.sh

status:
	./scripts/status.sh

logs:
	./scripts/logs.sh

stop:
	./scripts/stop.sh

eval:
	./scripts/evalscope-test.sh all

acceptance:
	./scripts/acceptance.sh

export-offline:
	./scripts/export-offline.sh
