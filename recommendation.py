"""Educational text for each OCT category shown in the web app.

This replaces the original treatment-and-schedule advice. The text only
explains WHAT each category means and what it can look like on an OCT scan.
It does not recommend drugs, doses, supplements, targets or follow-up schedules,
because a student project cannot make those decisions safely.
"""

DISCLAIMER = (
    "**Educational use only.** This application is a university deep-learning project. "
    "It is **not** a medical device, has **not** been clinically validated, and must not be "
    "used to diagnose, treat or rule out any eye condition. OCT images must be interpreted by "
    "a qualified eye-care professional together with a clinical examination. If you have "
    "concerns about your vision, please consult an ophthalmologist or optometrist."
)

EXPLANATION_NOTE = (
    "The model always chooses one of the four categories, even for images that are not "
    "retinal OCT scans or that show other conditions. A high confidence value does not "
    "prove the prediction is correct."
)

CLASS_INFO = {
    "CNV": {
        "full_name": "Choroidal Neovascularization (CNV)",
        "summary": (
            "CNV means abnormal new blood vessels grow from the choroid (the vessel layer "
            "under the retina) toward the retina. These fragile vessels can leak fluid or "
            "blood. CNV is most often linked to wet (neovascular) age-related macular "
            "degeneration, but it can also occur in other retinal diseases."
        ),
        "oct_features": [
            "Fluid beneath or within the retina (subretinal or intraretinal fluid)",
            "A raised or irregular layer under the retina where the abnormal vessels sit",
            "Retinal thickening near the macula (the centre of the retina)",
        ],
        "note": ("In this dataset the CNV class also includes scans with subretinal fibrosis. "
                 "Findings of this kind are normally assessed by a retina specialist."),
    },
    "DME": {
        "full_name": "Diabetic Macular Edema (DME)",
        "summary": (
            "DME is swelling of the macula caused by fluid leaking from damaged retinal "
            "blood vessels in people with diabetes. Because the macula is responsible for "
            "sharp central vision, swelling there can blur vision."
        ),
        "oct_features": [
            "Thickening of the central retina",
            "Fluid-filled spaces (cysts) inside the retinal layers",
            "Loss of the normal dip at the centre of the macula (the foveal contour)",
        ],
        "note": ("DME is a complication related to diabetes; its assessment involves the eye "
                 "examination as well as OCT imaging."),
    },
    "DRUSEN": {
        "full_name": "Drusen (associated with age-related macular degeneration)",
        "summary": (
            "Drusen are small yellowish deposits that build up beneath the retina. Small "
            "drusen are common with ageing, while larger or more numerous drusen are "
            "associated with a higher chance of developing age-related macular degeneration "
            "(AMD). Drusen alone do not mean someone has AMD."
        ),
        "oct_features": [
            "Small bumps or elevations along the layer beneath the retina",
            "Irregular, undulating appearance of that layer",
            "Usually no large pockets of fluid inside the retina",
        ],
        "note": ("This model cannot measure drusen size or number, which are the details "
                 "that matter clinically. Drusen can be hard to separate from the other "
                 "categories, so check the per-class results on the Model Evaluation page."),
    },
    "NORMAL": {
        "full_name": "Normal retinal OCT appearance",
        "summary": (
            "A normal OCT scan shows evenly layered retina with a smooth dip at the centre "
            "(the foveal depression) and no obvious fluid or swelling."
        ),
        "oct_features": [
            "Preserved foveal contour",
            "Regular, well-defined retinal layers",
            "No visible fluid, swelling or deposits",
        ],
        "note": ("A 'normal' model output does not guarantee healthy eyes. Many eye conditions "
                 "cannot be seen on a single OCT slice, and the model only knows four categories."),
    },
}


def get_class_info(class_name: str) -> dict:
    """Return the educational entry for a class (KeyError if the name is unknown)."""
    return CLASS_INFO[class_name]


def is_abnormal_oct_prediction(class_name: str) -> bool:
    """Group the three abnormal OCT labels separately from the NORMAL label."""
    if class_name not in CLASS_INFO:
        raise KeyError(f"Unknown OCT class: {class_name}")
    return class_name != "NORMAL"
