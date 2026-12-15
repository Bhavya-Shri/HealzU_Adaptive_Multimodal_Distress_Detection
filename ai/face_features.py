
def extract_face_features(blendshapes):
    """
    Convert MediaPipe blendshape outputs
    into structured facial movement features.
    """

    b = {
        item.category_name: item.score
        for item in blendshapes
    }

    def avg(left, right):
        return (b.get(left, 0.0) + b.get(right, 0.0)) / 2

    features = {
        "brow_lower": avg(
            "browDownLeft",
            "browDownRight"
        ),

        "eye_squeeze": avg(
            "eyeSquintLeft",
            "eyeSquintRight"
        ),

        "mouth": (
            avg("mouthPressLeft", "mouthPressRight")
            + avg("mouthFrownLeft", "mouthFrownRight")
        ) / 2,

        "smile": avg(
            "mouthSmileLeft",
            "mouthSmileRight"
        ),

        "jaw_open": b.get("jawOpen", 0.0),

        "eye_blink": avg(
            "eyeBlinkLeft",
            "eyeBlinkRight"
        ),

        "brow_inner_up": b.get("browInnerUp", 0.0),
    }

    return features


if __name__ == "__main__":
    sample = [
        type("Blendshape", (), {
            "category_name": "browDownLeft",
            "score": 0.8
        })(),
        type("Blendshape", (), {
            "category_name": "browDownRight",
            "score": 0.6
        }),
    ]

    print(extract_face_features(sample))