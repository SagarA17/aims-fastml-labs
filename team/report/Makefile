# Build the report and enforce the page limit: 3 or 4 pages, no tolerance.
MIN_PAGES := 3
MAX_PAGES := 4

all: main.pdf pages

main.pdf: main.tex preamble.tex references.tex $(wildcard sections/*.tex sections/*/*.tex figures/*)
	pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null
	pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null

pages: main.pdf
	@n=$$(pdfinfo main.pdf | awk '/^Pages:/{print $$2}'); \
	if [ $$n -lt $(MIN_PAGES) ] || [ $$n -gt $(MAX_PAGES) ]; then \
	  echo "FAIL: main.pdf has $$n pages (must be $(MIN_PAGES)-$(MAX_PAGES))"; exit 1; \
	else echo "OK: main.pdf has $$n pages"; fi

# List placeholders still to fill
check:
	@grep -rn '\\ph{' sections references.tex || echo "No placeholders left."

clean:
	rm -f *.aux *.log *.out *.toc

.PHONY: all pages check clean
