from wook.check import check as generate_number
from wook.park import parkseat
from wook.wook_v2 import app, main

app.add_api_route("/check", generate_number, methods=["GET"])
app.add_api_route("/parkseat", parkseat, methods=["POST"])


if __name__ == "__main__":
    main()