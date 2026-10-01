FROM python:3.11-alpine AS builder

WORKDIR /build
COPY MELIStroke.html stroke_main.html stroke_integration.css stroke_integration.js build_html.py ./
RUN python build_html.py

FROM nginx:alpine
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=builder /build/MELIStroke.html /usr/share/nginx/html/index.html
COPY --from=builder /build/MELIStroke.html /usr/share/nginx/html/MELIStroke.html
EXPOSE 80
