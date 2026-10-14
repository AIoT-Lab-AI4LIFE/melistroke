FROM python:3.11-alpine AS builder

WORKDIR /build
COPY stroke_inference/assets/MELIStroke_Standalone.html /build/assets/MELIStroke_Standalone.html
COPY stroke_inference/ui/stroke_main.html stroke_inference/ui/stroke_integration.css stroke_inference/ui/stroke_integration.js stroke_inference/ui/build_html.py /build/ui/
RUN python /build/ui/build_html.py

FROM nginx:alpine
COPY stroke_inference/ui/nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=builder /build/ui/MELIStroke.html /usr/share/nginx/html/index.html
COPY --from=builder /build/ui/MELIStroke.html /usr/share/nginx/html/MELIStroke.html
EXPOSE 80
