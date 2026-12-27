"""Generates samples/employee_handbook.pdf, a synthetic 8-page handbook used for testing
and evaluation (one policy topic per page). Requires: pip install reportlab"""
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

SECTIONS = [
 ("1. Leave Policy", [
  "Every full-time employee receives 24 days of paid annual leave per calendar year. Leave accrues monthly and may be taken after the probation period ends.",
  "Up to 10 unused days may be carried forward into the next year. Any balance above that limit lapses on 31 March.",
  "Employees are entitled to 12 days of paid sick leave per year. A medical certificate is required when an absence lasts more than 3 consecutive days."]),
 ("2. Remote and Hybrid Work", [
  "Northwind follows a hybrid model. Employees work from the office three days a week, and the remaining two days may be worked from home.",
  "Everyone must be reachable during core hours, which run from 11:00 to 16:00 local time. Meetings are scheduled inside this window wherever possible.",
  "Employees working from home can claim Wi-Fi reimbursement of up to 1,500 rupees per month with a copy of the bill."]),
 ("3. Travel and Expenses", [
  "Food and beverages during business travel are reimbursed up to 1,200 rupees per day. Alcohol is never reimbursable.",
  "A receipt must accompany every expense claim above 500 rupees. Claims below that amount need only a short description.",
  "All claims must be submitted within 30 days of the expense. Late claims are rejected unless a director approves an exception."]),
 ("4. Information Security", [
  "Passwords must contain at least 14 characters and must not be reused across systems. Multi-factor authentication is mandatory for email, the VPN and the code repository.",
  "If a laptop or phone is lost or stolen, report it to the security desk at extension 4411 within 2 hours. The device will be wiped remotely.",
  "Never share credentials over chat or email. Phishing attempts should be forwarded to the security mailbox."]),
 ("5. Performance Reviews", [
  "Performance appraisals are held twice a year, in April and October. Each review combines a self-assessment, manager feedback and peer input.",
  "Ratings use a scale from 1 to 5, where 3 means fully meets expectations. Promotions are decided only in the October cycle.",
  "Employees who receive a rating of 2 or below are placed on a 90-day improvement plan with fortnightly check-ins."]),
 ("6. Parental Leave", [
  "The primary caregiver is entitled to 26 weeks of paid parental leave, and the secondary caregiver to 8 weeks. Leave may begin up to 4 weeks before the expected date.",
  "After returning, employees can phase back in over 4 weeks at 80 percent of their usual hours without any change in pay.",
  "Adoption and surrogacy are treated the same as birth for the purposes of this policy."]),
 ("7. Learning and Development", [
  "Each employee has an annual learning budget of 40,000 rupees for courses, books, certifications and conferences. The budget does not roll over.",
  "Spending needs prior written approval from the line manager. Courses should be completed within 6 months, or the fee must be repaid.",
  "Employees are encouraged to share what they learn in the monthly internal tech talk."]),
 ("8. Equipment", [
  "Laptops are replaced every 3 years. Earlier replacement is possible only when the device is damaged beyond repair.",
  "Extra monitors, keyboards and chairs can be requested through the IT portal and are delivered within 10 working days.",
  "All company devices must be returned within 5 working days of the last day of employment. Final dues are released after the return is verified."]),
]

if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "samples" / "employee_handbook.pdf"
    out.parent.mkdir(exist_ok=True)
    ss = getSampleStyleSheet()
    story = []
    for i, (title, paras) in enumerate(SECTIONS):
        story.append(Paragraph(title, ss["Heading1"]))
        for p in paras:
            story += [Paragraph(p, ss["BodyText"]), Spacer(1, 10)]
        if i < len(SECTIONS) - 1:
            story.append(PageBreak())
    SimpleDocTemplate(str(out), pagesize=A4, title="Northwind Employee Handbook").build(story)
    print("wrote", out)
