import pytest

from b3rb_ros_line_follower.b3rb_ros_line_follower import letter_for, normalize_target


@pytest.mark.parametrize('raw, expected', [
    ('{LOC: PATIENT_1}', 'PATIENT_1'),   # regression: lazy regex used to return 'P'
    ('{loc:hospital_2}', 'HOSPITAL_2'),
    ('  b ', 'B'),
    ('A', 'A'),
    (None, None),
])
def test_normalize_target(raw, expected):
    assert normalize_target(raw) == expected


@pytest.mark.parametrize('text, expected', [
    ('PATIENT_1', 'A'), ('PATIENT_2', 'B'), ('PATIENT_3', 'C'),
    ('HOSPITAL_1', 'X'), ('HOSPITAL_2', 'Y'), ('HOSPITAL_3', 'Z'),
    ('Y', 'Y'),
    ('FAKE_HOSPITAL', None),
    ('OK', None),
])
def test_letter_for(text, expected):
    assert letter_for(text) == expected


def test_qr_payload_matches_server_letter():
    # A scanned QR and the server's bare-letter target must compare equal.
    assert letter_for(normalize_target('{LOC: HOSPITAL_3}')) == letter_for(normalize_target('z'))
