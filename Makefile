.PHONY: build fly report test lint sitl

# Compose labels the images it builds, so a container made from them counts as a part of the project.
# A flight ends as soon as one of its parts does: without this label, `make test` in another terminal
# would end it in the air.
RUN := docker run --rm --label com.docker.compose.project=none

build:           ## both images; PX4 is compiled from source, so the first time takes a while
	docker compose build

fly:             ## one flight in the simulator, then its report; out/last/ is overwritten
	mkdir -p out/last
	docker compose up --exit-code-from patrol; code=$$?; docker compose down; $(MAKE) report; exit $$code

report:          ## numbers and pictures from the recording in out/last/
	$(RUN) -v "$(CURDIR)/out/last:/out" copter-onboard sh -c \
		'flight_report /out/bag --route $$SHARE/routes/yard.yaml --building 12 -12 18 16; \
		chown -R --reference=/out /out'

test:            ## all tests, in the image that flies: needs ROS
	$(RUN) -v "$(CURDIR):/repo:ro" -w /repo -e PYTHONDONTWRITEBYTECODE=1 copter-onboard \
		python3 -m pytest -q -p no:cacheprovider

lint:
	ruff check .

sitl:            ## every scenario in the simulator, judged by where the copter really was
	sitl/run.py
